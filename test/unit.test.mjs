/**
 * Unit tests for the pure parts of the pipeline: the exporters, the geometry
 * de-interleaver and the shader analyser. These need no browser, so they run in
 * plain node and catch the failure modes that are hardest to see by eye —
 * malformed GLB offsets, wrong attribute identification, misread strides.
 */

import test from 'node:test';
import assert from 'node:assert/strict';

import { Scene, Semantic, PrimitiveMode } from '../src/shared/ir.js';
import { exportGLB } from '../src/exporters/glb.js';
import { exportOBJ } from '../src/exporters/obj.js';
import { crc32 } from '../src/exporters/zip.js';
import { extractAttribute, extractIndices, decodeHalf, GLType, compactIndexedMesh, decodeOctahedralNormals } from '../src/main/gl/geometry.js';
import { analyzeShaders, resolveSemantic, inferFromData, choosePositionFallback, findDecodeByName } from '../src/main/gl/semantics.js';
import { compactSkin, looksLikeBoneMatrixUniform } from '../src/main/gl/skinning.js';
import { slotForUniform, classifyTexture, classifyAlpha, readColorSwatch } from '../src/main/gl/materials.js';
import { isBlank } from '../src/main/gl/textures.js';
import { decodeVertexAttribute, describeFormat, topologyToMode } from '../src/main/gpu/formats.js';
import { analyzeWGSL, semanticFromFormat } from '../src/main/gpu/wgsl.js';
import { coerce, DEFAULTS } from '../src/shared/settings.js';

// A unit cube, so every assertion has a known-correct answer.
const CUBE_POSITIONS = new Float32Array([
	-1, -1, -1, 1, -1, -1, 1, 1, -1, -1, 1, -1,
	-1, -1, 1, 1, -1, 1, 1, 1, 1, -1, 1, 1,
]);
const CUBE_INDICES = new Uint32Array([
	0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6,
	0, 4, 5, 0, 5, 1, 3, 2, 6, 3, 6, 7,
	0, 3, 7, 0, 7, 4, 1, 5, 6, 1, 6, 2,
]);

function cubeScene() {
	const scene = new Scene({ source: 'test://cube' });
	const mesh = scene.addMesh({
		name: 'cube',
		attributes: {
			[Semantic.POSITION]: { array: CUBE_POSITIONS, components: 3 },
		},
		indices: CUBE_INDICES,
		mode: PrimitiveMode.TRIANGLES,
	});
	scene.addNode({ name: 'cube_node', mesh });
	return scene;
}

// ---------------------------------------------------------------- GLB writer

test('GLB: header is well formed', () => {
	const { files } = exportGLB(cubeScene(), { basename: 'cube' });
	assert.equal(files.length, 1);
	assert.equal(files[0].name, 'cube.glb');

	const bytes = files[0].data;
	const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

	assert.equal(view.getUint32(0, true), 0x46546c67, 'magic must be glTF');
	assert.equal(view.getUint32(4, true), 2, 'version must be 2');
	assert.equal(view.getUint32(8, true), bytes.byteLength, 'declared length must match actual');
	assert.equal(bytes.byteLength % 4, 0, 'total length must be 4-aligned');
});

test('GLB: chunks parse and JSON is valid', () => {
	const { files } = exportGLB(cubeScene(), { basename: 'cube' });
	const bytes = files[0].data;
	const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

	const jsonLength = view.getUint32(12, true);
	assert.equal(view.getUint32(16, true), 0x4e4f534a, 'first chunk must be JSON');
	assert.equal(jsonLength % 4, 0, 'JSON chunk must be 4-aligned');

	const json = JSON.parse(new TextDecoder().decode(bytes.subarray(20, 20 + jsonLength)));
	assert.equal(json.asset.version, '2.0');
	assert.equal(json.meshes.length, 1);
	assert.equal(json.nodes.length, 1);

	const binOffset = 20 + jsonLength;
	assert.equal(view.getUint32(binOffset + 4, true), 0x004e4942, 'second chunk must be BIN');

	const binLength = view.getUint32(binOffset, true);
	assert.equal(binOffset + 8 + binLength, bytes.byteLength, 'BIN chunk must consume the rest');
});

test('GLB: POSITION accessor carries correct bounds', () => {
	const { files } = exportGLB(cubeScene());
	const bytes = files[0].data;
	const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
	const jsonLength = view.getUint32(12, true);
	const json = JSON.parse(new TextDecoder().decode(bytes.subarray(20, 20 + jsonLength)));

	const positionAccessor = json.accessors[json.meshes[0].primitives[0].attributes.POSITION];
	assert.equal(positionAccessor.type, 'VEC3');
	assert.equal(positionAccessor.componentType, 5126);
	assert.equal(positionAccessor.count, 8);
	assert.deepEqual(positionAccessor.min, [-1, -1, -1]);
	assert.deepEqual(positionAccessor.max, [1, 1, 1]);
});

test('GLB: vertex data round-trips byte-exact', () => {
	const { files } = exportGLB(cubeScene());
	const bytes = files[0].data;
	const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
	const jsonLength = view.getUint32(12, true);
	const json = JSON.parse(new TextDecoder().decode(bytes.subarray(20, 20 + jsonLength)));
	const binStart = 20 + jsonLength + 8;

	const accessor = json.accessors[json.meshes[0].primitives[0].attributes.POSITION];
	const bufferView = json.bufferViews[accessor.bufferView];
	const offset = binStart + bufferView.byteOffset;

	const recovered = new Float32Array(bytes.buffer.slice(
		bytes.byteOffset + offset,
		bytes.byteOffset + offset + accessor.count * 3 * 4
	));

	assert.deepEqual(Array.from(recovered), Array.from(CUBE_POSITIONS));
});

test('GLB: bufferView offsets are 4-aligned', () => {
	const scene = cubeScene();
	// Add an odd-length image to try to knock alignment out.
	scene.addImage({ name: 'odd', mimeType: 'image/png', data: new Uint8Array(7), width: 1, height: 1, key: 'odd' });

	const { files } = exportGLB(scene);
	const bytes = files[0].data;
	const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
	const jsonLength = view.getUint32(12, true);
	const json = JSON.parse(new TextDecoder().decode(bytes.subarray(20, 20 + jsonLength)));

	for (const bufferView of json.bufferViews) {
		assert.equal((bufferView.byteOffset ?? 0) % 4, 0, 'every bufferView must be 4-aligned');
	}
});

test('GLB: JOINTS_0 is written as an integer type, not float', () => {
	const scene = new Scene();
	const mesh = scene.addMesh({
		attributes: {
			[Semantic.POSITION]: { array: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), components: 3 },
			[Semantic.JOINTS_0]: { array: new Float32Array([0, 1, 2, 3, 1, 2, 3, 4, 2, 3, 4, 5]), components: 4 },
			[Semantic.WEIGHTS_0]: { array: new Float32Array(12).fill(0.25), components: 4 },
		},
		mode: PrimitiveMode.TRIANGLES,
	});
	scene.addNode({ mesh });

	const { files } = exportGLB(scene);
	const bytes = files[0].data;
	const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
	const jsonLength = view.getUint32(12, true);
	const json = JSON.parse(new TextDecoder().decode(bytes.subarray(20, 20 + jsonLength)));

	const attributes = json.meshes[0].primitives[0].attributes;
	assert.equal(json.accessors[attributes.JOINTS_0].componentType, 5123, 'JOINTS_0 must be UNSIGNED_SHORT');
	assert.equal(json.accessors[attributes.WEIGHTS_0].componentType, 5126, 'WEIGHTS_0 must be FLOAT');
});

test('GLB: mismatched attribute lengths are truncated to a common count', () => {
	const scene = new Scene();
	const mesh = scene.addMesh({
		attributes: {
			// 4 positions but only 3 normals — glTF requires equal counts.
			[Semantic.POSITION]: { array: new Float32Array(12), components: 3 },
			[Semantic.NORMAL]: { array: new Float32Array(9), components: 3 },
		},
		mode: PrimitiveMode.TRIANGLES,
	});
	scene.addNode({ mesh });

	const { files } = exportGLB(scene);
	const bytes = files[0].data;
	const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
	const jsonLength = view.getUint32(12, true);
	const json = JSON.parse(new TextDecoder().decode(bytes.subarray(20, 20 + jsonLength)));

	const attributes = json.meshes[0].primitives[0].attributes;
	const positionCount = json.accessors[attributes.POSITION].count;
	const normalCount = json.accessors[attributes.NORMAL].count;
	assert.equal(positionCount, normalCount);
	assert.equal(positionCount, 3);
});

test('GLB: out-of-range indices are dropped', () => {
	const scene = new Scene();
	const mesh = scene.addMesh({
		attributes: { [Semantic.POSITION]: { array: new Float32Array(9), components: 3 } },
		indices: new Uint32Array([0, 1, 2, 0, 1, 99]), // 99 exceeds the 3 vertices
		mode: PrimitiveMode.TRIANGLES,
	});
	scene.addNode({ mesh });

	const { files } = exportGLB(scene);
	const bytes = files[0].data;
	const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
	const jsonLength = view.getUint32(12, true);
	const json = JSON.parse(new TextDecoder().decode(bytes.subarray(20, 20 + jsonLength)));

	const indices = json.accessors[json.meshes[0].primitives[0].indices];
	assert.equal(indices.count % 3, 0, 'index count must stay a whole number of triangles');
	assert.equal(indices.count, 3, 'the triangle containing the bad index must be dropped');
});

test('GLB: a skin emits joint nodes and identity inverse bind matrices', () => {
	const scene = new Scene();
	const skin = scene.addSkin({
		name: 'rig',
		// Two bones: identity, and a translation by (5, 0, 0).
		matrices: [
			[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
			[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 5, 0, 0, 1],
		],
	});
	const mesh = scene.addMesh({
		attributes: {
			[Semantic.POSITION]: { array: new Float32Array(9), components: 3 },
			[Semantic.JOINTS_0]: { array: new Uint16Array([0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0]), components: 4 },
			[Semantic.WEIGHTS_0]: { array: new Float32Array(12).fill(0.25), components: 4 },
		},
		mode: PrimitiveMode.TRIANGLES,
		skin,
	});
	scene.addNode({ name: 'character', mesh });

	const { files } = exportGLB(scene);
	const bytes = files[0].data;
	const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
	const jsonLength = view.getUint32(12, true);
	const json = JSON.parse(new TextDecoder().decode(bytes.subarray(20, 20 + jsonLength)));

	assert.equal(json.skins.length, 1);
	assert.equal(json.skins[0].joints.length, 2, 'one joint node per bone');

	// The mesh node must reference the skin.
	const meshNode = json.nodes.find(n => n.mesh !== undefined);
	assert.equal(meshNode.skin, 0);

	// The second joint must carry the bone's transform.
	const secondJoint = json.nodes[json.skins[0].joints[1]];
	assert.deepEqual(secondJoint.matrix.slice(12, 15), [5, 0, 0]);

	// Inverse bind matrices are identity, since the uploaded bone matrices
	// already fold them in.
	const ibm = json.accessors[json.skins[0].inverseBindMatrices];
	assert.equal(ibm.type, 'MAT4');
	assert.equal(ibm.count, 2);
});

test('skinning: compactSkin drops unused joints and remaps indices', () => {
	// Ten declared bones, but the mesh only touches 3 and 7.
	const bones = Array.from({ length: 10 }, (_, i) => [
		1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, i, 0, 0, 1,
	]);
	const joints = { array: new Float32Array([3, 7, 3, 3]), components: 4 };

	const result = compactSkin(bones, joints);
	assert.equal(result.matrices.length, 2, 'only referenced joints survive');
	assert.deepEqual(Array.from(result.remapped), [0, 1, 0, 0]);
	assert.equal(result.matrices[0][12], 3, 'compact joint 0 is original bone 3');
	assert.equal(result.matrices[1][12], 7, 'compact joint 1 is original bone 7');
});

test('skinning: out-of-range joint indices do not produce invalid output', () => {
	const bones = [[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]];
	const joints = { array: new Float32Array([0, 99, 0, 0]), components: 4 };

	const result = compactSkin(bones, joints);
	for (const index of result.remapped) {
		assert.ok(index < result.matrices.length, 'every index must address a real joint');
	}
});

// ---------------------------------------------------------------- OBJ writer

test('OBJ: emits the expected vertex and face counts', () => {
	const { files } = exportOBJ(cubeScene(), { basename: 'cube' });
	const obj = files.find(f => f.name === 'cube.obj').data;

	const vertices = obj.split('\n').filter(l => l.startsWith('v '));
	const faces = obj.split('\n').filter(l => l.startsWith('f '));

	assert.equal(vertices.length, 8);
	assert.equal(faces.length, 12, 'a cube is 12 triangles');
	assert.match(obj, /^mtllib cube\.mtl$/m);
});

test('OBJ: node transforms are baked into positions', () => {
	const scene = new Scene();
	const mesh = scene.addMesh({
		attributes: { [Semantic.POSITION]: { array: new Float32Array([1, 2, 3]), components: 3 } },
		mode: PrimitiveMode.TRIANGLES,
	});
	// Column-major translation by (10, 20, 30).
	scene.addNode({ mesh, matrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 10, 20, 30, 1] });

	const { files } = exportOBJ(scene);
	const obj = files[0].data;
	assert.match(obj, /^v 11 22 33$/m);
});

test('OBJ: triangle strips are triangulated with alternating winding', () => {
	const scene = new Scene();
	const mesh = scene.addMesh({
		attributes: { [Semantic.POSITION]: { array: new Float32Array(12), components: 3 } },
		indices: new Uint32Array([0, 1, 2, 3]),
		mode: PrimitiveMode.TRIANGLE_STRIP,
	});
	scene.addNode({ mesh });

	const { files } = exportOBJ(scene);
	const faces = files[0].data.split('\n').filter(l => l.startsWith('f '));
	assert.equal(faces.length, 2, 'a 4-index strip is 2 triangles');
	assert.equal(faces[0], 'f 1 2 3');
	assert.equal(faces[1], 'f 2 4 3', 'second triangle must be reverse-wound');
});

// ------------------------------------------------------------------- geometry

test('geometry: de-interleaves a strided buffer', () => {
	// Two vertices: position (3 floats) then uv (2 floats) = 20-byte stride.
	const source = new Float32Array([
		1, 2, 3, 0.5, 0.25,
		4, 5, 6, 0.75, 0.5,
	]);

	const positions = extractAttribute(source.buffer, {
		size: 3, type: GLType.FLOAT, normalized: false, stride: 20, offset: 0,
	}, 0, 2);
	assert.deepEqual(Array.from(positions.array), [1, 2, 3, 4, 5, 6]);

	const uvs = extractAttribute(source.buffer, {
		size: 2, type: GLType.FLOAT, normalized: false, stride: 20, offset: 12,
	}, 0, 2);
	assert.deepEqual(Array.from(uvs.array), [0.5, 0.25, 0.75, 0.5]);
});

test('geometry: honours the draw range rather than reading the whole buffer', () => {
	const source = new Float32Array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]);
	const result = extractAttribute(source.buffer, {
		size: 3, type: GLType.FLOAT, normalized: false, stride: 0, offset: 0,
	}, 1, 2);
	assert.deepEqual(Array.from(result.array), [1, 1, 1, 2, 2, 2]);
});

test('geometry: un-normalizes integer attributes', () => {
	const source = new Uint16Array([0, 65535, 32767, 0]);
	const result = extractAttribute(source.buffer, {
		size: 2, type: GLType.UNSIGNED_SHORT, normalized: true, stride: 0, offset: 0,
	}, 0, 2);
	assert.equal(result.array[0], 0);
	assert.equal(result.array[1], 1);
	assert.ok(Math.abs(result.array[2] - 0.5) < 0.001);
});

test('geometry: reads past the end of a buffer without throwing', () => {
	const source = new Float32Array([1, 2, 3]);
	const result = extractAttribute(source.buffer, {
		size: 3, type: GLType.FLOAT, normalized: false, stride: 0, offset: 0,
	}, 0, 100);
	assert.equal(result.array.length, 3, 'only the readable vertex should come back');
});

test('geometry: decodes half floats', () => {
	assert.equal(decodeHalf(0x3c00), 1);
	assert.equal(decodeHalf(0x0000), 0);
	assert.equal(decodeHalf(0xc000), -2);
});

test('geometry: reads index buffers of each width', () => {
	const shorts = new Uint16Array([0, 1, 2, 3]);
	assert.deepEqual(
		Array.from(extractIndices(shorts.buffer, GLType.UNSIGNED_SHORT, 0, 4)),
		[0, 1, 2, 3]
	);

	const ints = new Uint32Array([10, 20, 30]);
	assert.deepEqual(
		Array.from(extractIndices(ints.buffer, GLType.UNSIGNED_INT, 0, 3)),
		[10, 20, 30]
	);

	// A non-zero byte offset, as produced by drawElements with an offset.
	assert.deepEqual(
		Array.from(extractIndices(shorts.buffer, GLType.UNSIGNED_SHORT, 4, 2)),
		[2, 3]
	);
});

// ------------------------------------------------------------------ semantics

test('semantics: identifies position from a minified shader by dataflow', () => {
	// Deliberately meaningless attribute names — the name table cannot help here.
	const vertex = `
		attribute vec3 a;
		attribute vec2 b;
		attribute vec3 c;
		uniform mat4 m, v, p;
		varying vec2 vb;
		void main() {
			vb = b;
			vec4 w = m * vec4(a, 1.0);
			gl_Position = p * v * w;
		}`;
	const fragment = `
		precision highp float;
		uniform sampler2D t;
		varying vec2 vb;
		void main() { gl_FragColor = texture2D(t, vb); }`;

	const map = analyzeShaders({ vertex, fragment });
	assert.equal(map.get('a'), Semantic.POSITION, 'the attribute reaching gl_Position is the position');
	assert.equal(map.get('b'), Semantic.TEXCOORD_0, 'the attribute reaching a sampler coord is a UV');
});

test('semantics: skinning attributes do not displace position', () => {
	const vertex = `
		attribute vec3 position;
		attribute vec4 skinIndex;
		attribute vec4 skinWeight;
		uniform mat4 boneMatrices[64];
		uniform mat4 projectionMatrix;
		void main() {
			mat4 skin = boneMatrices[int(skinIndex.x)] * skinWeight.x;
			gl_Position = projectionMatrix * skin * vec4(position, 1.0);
		}`;

	const map = analyzeShaders({ vertex, fragment: '' });
	assert.equal(map.get('position'), Semantic.POSITION);
});

test('semantics: falls back to structural inference for unit-length vectors', () => {
	const normals = new Float32Array([0, 1, 0, 1, 0, 0, 0, 0, 1]);
	assert.equal(inferFromData({ array: normals, components: 3 }, {}), Semantic.NORMAL);

	const uvs = new Float32Array([0, 0, 0.5, 0.5, 1, 1]);
	assert.equal(inferFromData({ array: uvs, components: 2 }, {}), Semantic.TEXCOORD_0);
});

test('semantics: tier order prefers shader analysis over the name table', () => {
	// The name says normal, the shader says it is the position. Shader wins.
	const shaderMap = new Map([['normal', Semantic.POSITION]]);
	const result = resolveSemantic('normal', shaderMap, null, {});
	assert.equal(result.semantic, Semantic.POSITION);
	assert.equal(result.tier, 1);

	const nameOnly = resolveSemantic('aVertexNormal', new Map(), null, {});
	assert.equal(nameOnly.semantic, Semantic.NORMAL);
	assert.equal(nameOnly.tier, 3);
});

// ----------------------------------------------------------------- materials

test('materials: recognises conventional sampler names exactly', () => {
	assert.equal(slotForUniform('map'), 'baseColor');
	assert.equal(slotForUniform('normalMap'), 'normal');
	assert.equal(slotForUniform('roughnessMap'), 'metallicRoughness');
	assert.equal(slotForUniform('emissiveMap'), 'emissive');
	assert.equal(slotForUniform('aoMap'), 'occlusion');
});

test('materials: recognises decorated and abbreviated sampler names', () => {
	// An unrecognised sampler exports a mesh with no texture, which reads as a
	// capture failure rather than the naming gap it actually is.
	assert.equal(slotForUniform('uTex'), 'baseColor');
	assert.equal(slotForUniform('u_tex0'), 'baseColor');
	assert.equal(slotForUniform('tDiffuse'), 'baseColor');
	assert.equal(slotForUniform('s_baseColour'), 'baseColor');
	assert.equal(slotForUniform('uAlbedoTexture'), 'baseColor');
	assert.equal(slotForUniform('material_MainTex'), 'baseColor');

	assert.equal(slotForUniform('uNormalTex'), 'normal');
	assert.equal(slotForUniform('t_bumpMap'), 'normal');
	assert.equal(slotForUniform('uMetalRoughTex'), 'metallicRoughness');
	assert.equal(slotForUniform('u_ORM'), 'metallicRoughness');
	assert.equal(slotForUniform('uEmissiveTex'), 'emissive');
	assert.equal(slotForUniform('u_occlusionTex'), 'occlusion');
});

test('materials: specific slots win over the base-color catch-all', () => {
	// "normalMap" contains "map"; the specific pattern must be tried first.
	assert.equal(slotForUniform('uNormalMap'), 'normal');
	assert.equal(slotForUniform('uRoughnessMap'), 'metallicRoughness');
	assert.equal(slotForUniform('uEmissiveMap'), 'emissive');
});

test('materials: leaves genuinely unrelated uniforms alone', () => {
	assert.equal(slotForUniform('uProjectionMatrix'), null);
	assert.equal(slotForUniform('uTime'), null);
	assert.equal(slotForUniform('lightDirection'), null);
	assert.equal(slotForUniform(''), null);
	assert.equal(slotForUniform(null), null);
});

// -------------------------------------------------------------------- WebGPU

test('webgpu: decodes an interleaved vertex buffer from its declared layout', () => {
	// position float32x3 at offset 0, uv float32x2 at offset 12, stride 20.
	const source = new Float32Array([
		1, 2, 3, 0.25, 0.5,
		4, 5, 6, 0.75, 1.0,
	]);

	const positions = decodeVertexAttribute(
		source.buffer, { format: 'float32x3', offset: 0, shaderLocation: 0 }, 20, 0, 2
	);
	assert.deepEqual(Array.from(positions.array), [1, 2, 3, 4, 5, 6]);

	const uvs = decodeVertexAttribute(
		source.buffer, { format: 'float32x2', offset: 12, shaderLocation: 1 }, 20, 0, 2
	);
	assert.deepEqual(Array.from(uvs.array), [0.25, 0.5, 0.75, 1]);
});

test('webgpu: un-normalizes unorm8x4 colors', () => {
	const source = new Uint8Array([0, 128, 255, 255]);
	const result = decodeVertexAttribute(
		source.buffer, { format: 'unorm8x4', offset: 0, shaderLocation: 0 }, 4, 0, 1
	);
	assert.equal(result.array[0], 0);
	assert.ok(Math.abs(result.array[1] - 128 / 255) < 1e-6);
	assert.equal(result.array[2], 1);
});

test('webgpu: format table reports component counts and sizes', () => {
	assert.deepEqual(
		{ ...describeFormat('float32x3'), read: undefined, name: undefined },
		{ components: 3, bytes: 12, read: undefined, name: undefined }
	);
	assert.equal(describeFormat('uint16x4').bytes, 8);
	assert.equal(describeFormat('not-a-format'), null);
});

test('webgpu: topology maps onto the IR primitive modes', () => {
	assert.equal(topologyToMode('triangle-list'), PrimitiveMode.TRIANGLES);
	assert.equal(topologyToMode('triangle-strip'), PrimitiveMode.TRIANGLE_STRIP);
	assert.equal(topologyToMode('line-list'), PrimitiveMode.LINES);
});

test('webgpu: WGSL analysis finds the position location through a struct', () => {
	const code = `
		struct VertexInput {
			@location(0) p: vec3<f32>,
			@location(1) t: vec2<f32>,
			@location(2) n: vec3<f32>,
		};
		struct VertexOutput {
			@builtin(position) clip: vec4<f32>,
			@location(0) uv: vec2<f32>,
		};
		@group(0) @binding(0) var<uniform> mvp: mat4x4<f32>;

		@vertex
		fn vs_main(input: VertexInput) -> VertexOutput {
			var out: VertexOutput;
			out.uv = input.t;
			out.clip = mvp * vec4<f32>(input.p, 1.0);
			return out;
		}`;

	const map = analyzeWGSL(code, 'vs_main');
	assert.equal(map.get(0), Semantic.POSITION, 'location 0 feeds the position builtin');

	// The output struct also declares @location(0), for uv. Input and output
	// locations are separate namespaces and must not be conflated.
	assert.notEqual(map.get(0), Semantic.TEXCOORD_0);

	// `t` and `n` are unidentifiable from the shader alone — no dataflow reaches
	// a sampler, and the names carry no meaning. The ripper falls back to the
	// declared vertex format for those, which is the honest division of labour.
	assert.equal(map.get(2), undefined);
	assert.equal(semanticFromFormat('float32x3', 2), Semantic.NORMAL);
	assert.equal(semanticFromFormat('float32x2', 1), Semantic.TEXCOORD_0);
});

test('webgpu: WGSL analysis resolves conventional names when dataflow cannot', () => {
	const code = `
		struct VSIn {
			@location(0) position: vec3<f32>,
			@location(1) normal: vec3<f32>,
			@location(2) texcoord: vec2<f32>,
			@location(3) joints: vec4<u32>,
			@location(4) weights: vec4<f32>,
		};
		@vertex
		fn main(v: VSIn) -> @builtin(position) vec4<f32> {
			return vec4<f32>(v.position, 1.0);
		}`;

	const map = analyzeWGSL(code, 'main');
	assert.equal(map.get(0), Semantic.POSITION);
	assert.equal(map.get(1), Semantic.NORMAL);
	assert.equal(map.get(2), Semantic.TEXCOORD_0);
	assert.equal(map.get(3), Semantic.JOINTS_0);
	assert.equal(map.get(4), Semantic.WEIGHTS_0);
});

test('webgpu: WGSL analysis handles inline location parameters', () => {
	const code = `
		@vertex
		fn main(@location(3) a: vec3<f32>, @location(4) b: vec2<f32>) -> @builtin(position) vec4<f32> {
			return vec4<f32>(a, 1.0);
		}`;

	const map = analyzeWGSL(code, 'main');
	assert.equal(map.get(3), Semantic.POSITION, 'the returned expression identifies the position');
});

// ------------------------------------------------------------------- settings

test('settings: every schema key has a default', () => {
	// This is the invariant that makes the old missing-key bug impossible:
	// storage is always queried with the full derived key set.
	assert.ok(Object.keys(DEFAULTS).length > 15);
	assert.ok('preserveTransforms' in DEFAULTS);
	assert.ok('hotkey' in DEFAULTS);
});

test('settings: coerce repairs corrupt values instead of propagating them', () => {
	const repaired = coerce({
		exportFormat: 'nonsense',
		maxTextureSize: 999999,
		overlayAutoHide: -5,
		hotkey: { code: 'F9', shift: true },
		logCategories: { geometry: false },
	});

	assert.equal(repaired.exportFormat, DEFAULTS.exportFormat, 'unknown enum falls back to default');
	assert.equal(repaired.maxTextureSize, DEFAULTS.maxTextureSize, 'out-of-range select falls back');
	assert.equal(repaired.overlayAutoHide, 0, 'numbers clamp to their minimum');
	assert.equal(repaired.hotkey.code, 'F9');
	assert.equal(repaired.hotkey.shift, true);
	assert.equal(repaired.hotkey.ctrl, false, 'missing modifiers default to false');
	assert.equal(repaired.logCategories.geometry, false);
	assert.equal(repaired.logCategories.textures, true, 'unlisted categories stay enabled');
});

test('settings: numeric select values survive string round-tripping', () => {
	// storage.sync can hand back numbers as strings via the options form.
	const repaired = coerce({ fallbackTextureSize: '2048' });
	assert.equal(repaired.fallbackTextureSize, 2048);
});

// ------------------------------------------------------------------------ zip

test('zip: crc32 matches the known reference value', () => {
	assert.equal(crc32(new TextEncoder().encode('123456789')), 0xcbf43926);
});

/** Split an exported GLB into its JSON document and binary chunk. */
function parseGLB(bytes) {
	const buffer = Uint8Array.from(bytes);
	const view = new DataView(buffer.buffer, buffer.byteOffset, buffer.byteLength);
	const jsonLength = view.getUint32(12, true);
	const json = JSON.parse(new TextDecoder().decode(buffer.subarray(20, 20 + jsonLength)));
	const binOffset = 20 + jsonLength;
	const binLength = view.getUint32(binOffset, true);
	return { json, bin: buffer.subarray(binOffset + 8, binOffset + 8 + binLength) };
}

// ------------------------------------------------- regressions from real rips
//
// Every test below was written against a specific failure observed capturing a
// real Sketchfab model, and each one was silent: the capture succeeded, the
// file validated, and the result was wrong.

test('semantics: a quantized position is not mistaken for a vertex colour', () => {
	// 4 x UNSIGNED_SHORT normalized is how Sketchfab stores positions. Any
	// normalized integer lands in 0..1 once un-normalized, so the old colour rule
	// matched it, POSITION went missing and the whole draw was discarded.
	const packed = new Float32Array(64 * 4);
	for (let i = 0; i < 64; i++) {
		packed[i * 4 + 0] = 0.1 + i * 0.001;
		packed[i * 4 + 1] = 0.4 + i * 0.002;
		packed[i * 4 + 2] = 0.7 - i * 0.001;
		packed[i * 4 + 3] = 1;
	}
	const attrib = { type: GLType.UNSIGNED_SHORT, normalized: true, size: 4 };
	assert.notEqual(
		inferFromData({ array: packed, components: 4 }, attrib),
		Semantic.COLOR_0,
		'wide normalized integers are packed data, not colour'
	);

	// A real vertex colour — 4 x UNSIGNED_BYTE — must still be recognised.
	assert.equal(
		inferFromData({ array: packed, components: 4 }, { type: GLType.UNSIGNED_BYTE, normalized: true, size: 4 }),
		Semantic.COLOR_0
	);
});

test('semantics: a name that says POSITION outranks a structural guess', () => {
	const packed = new Float32Array(32 * 4).fill(0.5);
	const attrib = { type: GLType.UNSIGNED_SHORT, normalized: true, size: 4 };
	const resolved = resolveSemantic('Vertex', new Map(), { array: packed, components: 4 }, attrib);
	assert.equal(resolved.semantic, Semantic.POSITION);
});

test('semantics: a draw with no POSITION falls back to the likeliest attribute', () => {
	const chosen = choosePositionFallback([
		{ name: 'Vertex', loc: 0, semantic: Semantic.COLOR_0, components: 4 },
		{ name: 'TexCoord0', loc: 1, semantic: Semantic.TEXCOORD_0, components: 2 },
	]);
	assert.equal(chosen?.name, 'Vertex');

	// Nothing plausible: better to skip than to invent geometry.
	assert.equal(choosePositionFallback([
		{ name: 'weights', loc: 3, semantic: Semantic.WEIGHTS_0, components: 4 },
	]), null);

	// Already has one; nothing to do.
	assert.equal(choosePositionFallback([
		{ name: 'a', loc: 0, semantic: Semantic.POSITION, components: 3 },
	]), null);
});

test('semantics: decode uniforms are found by name when there is no shader source', () => {
	assert.deepEqual(findDecodeByName(['uQVS', 'uQVT', 'uHalton']), { scale: 'uQVS', offset: 'uQVT' });
	assert.equal(findDecodeByName(['uHalton', 'uNearFar']), null);
});

test('geometry: octahedral normals expand to unit vectors', () => {
	// Two components cannot be a direction; they are an octahedral projection.
	const encoded = new Float32Array([0, 0, 1, 0, 0, -1, 0.5, 0.5, -0.5, 0.5]);
	const { array, components } = decodeOctahedralNormals({ array: encoded, components: 2 });

	assert.equal(components, 3);
	assert.equal(array.length, 15);
	for (let i = 0; i < 5; i++) {
		const length = Math.hypot(array[i * 3], array[i * 3 + 1], array[i * 3 + 2]);
		assert.ok(Math.abs(length - 1) < 1e-5, `normal ${i} must be unit length, got ${length}`);
	}
	// (0,0) is the +Z pole.
	assert.ok(Math.abs(array[2] - 1) < 1e-6);
});

test('geometry: compaction drops unreferenced vertices and renumbers indices', () => {
	// Vertices 1 and 3 are never referenced — the shape of a draw reading a small
	// range out of a large shared buffer, measured at 37.7% waste on a real rip.
	const attributes = {
		POSITION: { array: new Float32Array([0,0,0, 9,9,9, 1,1,1, 8,8,8, 2,2,2]), components: 3 },
		TEXCOORD_0: { array: new Float32Array([0,0, 9,9, 1,1, 8,8, 2,2]), components: 2 },
	};
	const indices = new Uint32Array([0, 2, 4]);

	const result = compactIndexedMesh(attributes, indices);

	assert.equal(result.removed, 2);
	assert.deepEqual(Array.from(result.indices), [0, 1, 2]);
	assert.deepEqual(Array.from(result.attributes.POSITION.array), [0,0,0, 1,1,1, 2,2,2]);
	assert.deepEqual(Array.from(result.attributes.TEXCOORD_0.array), [0,0, 1,1, 2,2]);
});

test('geometry: compaction leaves a fully referenced mesh untouched', () => {
	const attributes = { POSITION: { array: new Float32Array([0,0,0, 1,1,1, 2,2,2]), components: 3 } };
	const indices = new Uint32Array([0, 1, 2]);
	const result = compactIndexedMesh(attributes, indices);
	assert.equal(result.removed, 0);
	assert.equal(result.attributes, attributes, 'no copy when there is nothing to drop');
});

test('glb: out-of-range indices drop whole triangles, not single indices', () => {
	// Dropping them individually shifts every later index into the wrong triangle,
	// quietly shredding the mesh instead of losing one face.
	const scene = new Scene();
	const mesh = scene.addMesh({
		name: 'partial',
		attributes: { [Semantic.POSITION]: { array: new Float32Array([0,0,0, 1,0,0, 0,1,0]), components: 3 } },
		// Second triangle references vertex 7, which does not exist.
		indices: new Uint32Array([0, 1, 2, 0, 7, 2]),
	});
	scene.addNode({ name: 'n', mesh });

	const { json, bin } = parseGLB(exportGLB(scene, { basename: 'x' }).files[0].data);
	const accessor = json.accessors[json.meshes[0].primitives[0].indices];
	assert.equal(accessor.count, 3, 'the whole bad triangle goes, and only it');

	const view = json.bufferViews[accessor.bufferView];
	const offset = (view.byteOffset ?? 0) + (accessor.byteOffset ?? 0);
	const indices = new Uint16Array(bin.buffer.slice(bin.byteOffset + offset, bin.byteOffset + offset + 6));
	assert.deepEqual(Array.from(indices), [0, 1, 2]);
});

test('glb: normals are written unit length whatever arrives', () => {
	// The Khronos validator reports non-unit normals once per vertex; one bad
	// encoding upstream produced 455,098 errors on a real capture.
	const scene = new Scene();
	const mesh = scene.addMesh({
		name: 'm',
		attributes: {
			[Semantic.POSITION]: { array: new Float32Array([0,0,0, 1,0,0, 0,1,0]), components: 3 },
			[Semantic.NORMAL]: { array: new Float32Array([0,0,0, 3,0,0, 0.5,0.5,0]), components: 3 },
		},
	});
	scene.addNode({ name: 'n', mesh });

	const { json, bin } = parseGLB(exportGLB(scene, { basename: 'x' }).files[0].data);
	const accessor = json.accessors[json.meshes[0].primitives[0].attributes.NORMAL];
	const view = json.bufferViews[accessor.bufferView];
	const offset = (view.byteOffset ?? 0) + (accessor.byteOffset ?? 0);
	const normals = new Float32Array(bin.buffer.slice(bin.byteOffset + offset, bin.byteOffset + offset + 36));

	for (let i = 0; i < 3; i++) {
		const length = Math.hypot(normals[i * 3], normals[i * 3 + 1], normals[i * 3 + 2]);
		assert.ok(Math.abs(length - 1) < 1e-5, `normal ${i} length was ${length}`);
	}
});

test('materials: an unlabelled texture is classified by its pixels', () => {
	const make = (r, g, b, a = 255) => {
		const pixels = new Uint8Array(64 * 64 * 4);
		for (let i = 0; i < pixels.length; i += 4) {
			pixels[i] = r; pixels[i + 1] = g; pixels[i + 2] = b; pixels[i + 3] = a;
		}
		return pixels;
	};

	assert.equal(classifyTexture(make(128, 128, 255)).slot, 'normal', 'flat tangent-space normal');
	assert.equal(classifyTexture(make(90, 90, 90)).slot, 'metallicRoughness', 'greyscale is a data map');
	assert.equal(classifyTexture(make(220, 120, 40)).slot, 'baseColor', 'saturated colour is albedo');
	// Atlas padding must not decide the answer.
	assert.equal(classifyTexture(make(255, 255, 255)).slot, 'baseColor', 'blank padding is never confidently typed');

	// Alpha zero is a legitimate value in a data map, not a reason to ignore the
	// pixel. Skipping these discarded 97% of a real Sketchfab normal map.
	assert.equal(classifyTexture(make(128, 128, 255, 0)).slot, 'normal', 'alpha zero does not hide a normal map');
});

test('materials: a packed two-channel normal map is recognised without blue dominance', () => {
	const SIZE = 64;
	const packed = new Uint8Array(SIZE * SIZE * 4);
	const grey = new Uint8Array(SIZE * SIZE * 4);

	for (let y = 0; y < SIZE; y++) {
		for (let x = 0; x < SIZE; x++) {
			const i = (y * SIZE + x) * 4;

			// BC5/DXT5nm-style: X and Y live in two arbitrary channels centred on
			// 128, the others are constant. Nothing here is blue-dominant. Smooth,
			// because real surface detail is.
			packed[i] = 94;                                                    // constant
			packed[i + 1] = Math.round(128 + 100 * Math.sin(x / 9));           // X
			packed[i + 2] = Math.round(128 + 100 * Math.cos(y / 11));          // Y
			packed[i + 3] = 128;                                               // constant

			// A varying greyscale map also lands inside the unit disk, so the disk
			// test alone would misfile it. Its channels are perfectly correlated.
			const v = Math.round(128 + 100 * Math.sin((x + y) / 13));
			grey[i] = grey[i + 1] = grey[i + 2] = v;
			grey[i + 3] = 255;
		}
	}

	assert.equal(classifyTexture(packed, SIZE).slot, 'normal', 'X/Y in two channels is a normal map');
	assert.notEqual(classifyTexture(grey, SIZE).slot, 'normal', 'a varying grey map is not a normal map');
});

test('materials: an incoherent readback is never filed into a PBR slot', () => {
	// Uncorrelated noise centred on 128 satisfies every statistical test for a
	// packed normal map — unit disk, zero correlation, centred channels. Only
	// spatial coherence separates it from real surface detail, and a real capture
	// produced exactly this and shaded the model through it.
	const SIZE = 64;
	let seed = 1;
	const random = () => (seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff;

	const noise = new Uint8Array(SIZE * SIZE * 4);
	for (let i = 0; i < noise.length; i += 4) {
		let x, y;
		do { x = random() * 2 - 1; y = random() * 2 - 1; } while (x * x + y * y > 1);
		noise[i] = 94;
		noise[i + 1] = Math.round(128 + 127 * x);
		noise[i + 2] = Math.round(128 + 127 * y);
		noise[i + 3] = 128;
	}

	// Statistics alone find this convincing, which is the whole problem.
	assert.equal(classifyTexture(noise).slot, 'normal', 'the shape alone is indistinguishable');

	// Given the width, coherence is checked and the noise is refused.
	const classified = classifyTexture(noise, SIZE);
	assert.equal(classified.slot, 'baseColor', 'incoherent pixels earn no PBR slot');
	assert.equal(classified.confidence, 0, 'and no confidence');
});

test('materials: alpha is read as coverage only when something is actually cut away', () => {
	const SIZE = 64;
	const build = alphaAt => {
		const pixels = new Uint8Array(SIZE * SIZE * 4);
		for (let i = 0, n = 0; i < pixels.length; i += 4, n++) {
			pixels[i] = 200; pixels[i + 1] = 180; pixels[i + 2] = 160;
			pixels[i + 3] = alphaAt(n);
		}
		return pixels;
	};

	// A packed normal map keeps X in alpha: mid-range, never reaching either end.
	// This is the case that must NOT turn a model transparent.
	const packedData = build(n => 40 + (n * 7) % 180);
	assert.equal(classifyAlpha(packedData), 'OPAQUE', 'a mid-range data channel is not coverage');

	assert.equal(classifyAlpha(build(() => 255)), 'OPAQUE', 'fully opaque');

	// Hair cards and eyelashes: hard cutout, thin antialiased fringe.
	const cutout = build(n => (n % 5 === 0 ? 0 : (n % 97 === 0 ? 128 : 255)));
	assert.equal(classifyAlpha(cutout), 'MASK', 'a bimodal cutout is a mask');

	// Broad partial coverage is real blending.
	const glass = build(n => (n % 3 === 0 ? 0 : 90 + (n % 60)));
	assert.equal(classifyAlpha(glass), 'BLEND', 'broad partial coverage blends');
});

test('materials: a tiny constant-colour texture becomes a factor, not an image', () => {
	// Sketchfab uploads a flat material colour as a 4x1 texture and leaves the
	// padding black. Sampled with the mesh's own UVs, that padding covers most of
	// the surface — which is how a white shoe exports as a black one.
	const swatch = new Uint8Array([245, 245, 245, 255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255]);
	const colour = readColorSwatch(swatch, 4, 1);

	assert.ok(colour, 'a 4x1 texture is a colour swatch');
	// sRGB 245 is linear ~0.90, not 0.96 — skipping the conversion reads too bright.
	assert.ok(Math.abs(colour[0] - 0.9046) < 0.01, `expected linear ~0.905, got ${colour[0]}`);
	assert.equal(colour[3], 1);

	// A real image is left alone however uniform it looks.
	assert.equal(readColorSwatch(new Uint8Array(64 * 64 * 4).fill(200), 64, 64), null);
});

test('textures: isBlank only rejects a uniform image, not a zero alpha channel', () => {
	const fill = (r, g, b, a) => {
		const pixels = new Uint8Array(16 * 16 * 4);
		for (let i = 0; i < pixels.length; i += 4) {
			pixels[i] = r; pixels[i + 1] = g; pixels[i + 2] = b; pixels[i + 3] = a;
		}
		return pixels;
	};

	assert.equal(isBlank(fill(0, 0, 0, 0)), true, 'an all-zero read is blank');
	assert.equal(isBlank(fill(12, 34, 56, 255)), true, 'a uniform image carries no information');

	// The case that used to be destroyed: real RGB content, alpha zero throughout.
	const packed = fill(0, 0, 0, 0);
	for (let i = 0; i < packed.length; i += 4) {
		packed[i] = i % 251; packed[i + 1] = 128; packed[i + 2] = (i * 7) % 253;
	}
	assert.equal(isBlank(packed), false, 'a data map with zero alpha is not blank');
});
