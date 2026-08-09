import { defineConfig } from '@playwright/test';

const PORT = 8931;

export default defineConfig({
	testDir: './test/e2e',
	testMatch: '**/*.spec.mjs',
	timeout: 60_000,
	expect: { timeout: 15_000 },
	fullyParallel: false,
	workers: 1,
	reporter: process.env.CI ? 'list' : [['list']],
	use: {
		baseURL: `http://localhost:${PORT}`,
	},
	webServer: {
		command: 'node test/e2e/server.mjs',
		url: `http://localhost:${PORT}/webgl1-cube.html`,
		reuseExistingServer: true,
		timeout: 20_000,
	},
});
