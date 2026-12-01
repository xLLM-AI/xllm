// Copyright 2026 The xLLM Authors. Licensed under the Apache License, Version 2.0.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
	getActiveSection,
	getHomePathname,
	getSidebarTabs,
	type SidebarEntry,
} from '../src/lib/sidebarSections.ts';

/** Mirrors the structure of the site sidebar with `currentHref` marked as the current page. */
function makeSidebar(locale: string, currentHref = ''): SidebarEntry[] {
	const toHref = (slug: string) => (slug ? `/${locale}/${slug}/` : `/${locale}/`);
	const link = (label: string, slug: string): SidebarEntry => ({
		type: 'link',
		label,
		href: toHref(slug),
		isCurrent: toHref(slug) === currentHref,
		badge: undefined,
		attrs: {},
	});
	const group = (label: string, entries: SidebarEntry[]): SidebarEntry => ({
		type: 'group',
		label,
		entries,
		collapsed: false,
		badge: undefined,
	});

	return [
		link('Home', ''),
		group('Getting Started', [
			link('Quick Start', 'getting_started/quick_start'),
			link('Launch xllm', 'getting_started/launch_xllm'),
			link('Supported Models', 'supported_models'),
		]),
		group('Hardware', [
			link('Hardware Platforms', 'hardware/overview'),
			link('Ascend NPU', 'hardware/ascend_npu'),
		]),
		group('User Guide', [
			group('Basic Usage', [
				link('Multi-Machine Deployment', 'basic_usage/multi_machine'),
				link('Online Service', 'basic_usage/online_service'),
			]),
			group('Advanced Features', [link('Async schedule', 'features/async_schedule')]),
		]),
		group('CookBook', [
			group('Qwen', [link('Qwen3', 'cookbook/autoregressive_models/qwen/qwen3')]),
		]),
		group('Developer Guide', [
			link('Code Architecture', 'dev_guide/code_arch'),
			link('CPP Framework', 'design/cpp_framework_python_model_architecture'),
		]),
		link('CLI Reference', 'cli_reference'),
	];
}

test('a page belongs to the tab whose sidebar entry contains it', () => {
	for (const [locale, pathname, expected] of [
		['en', '/en/getting_started/launch_xllm/', 'Getting Started'],
		['en', '/en/basic_usage/multi_machine/', 'User Guide'],
		['en', '/en/features/async_schedule/', 'User Guide'],
		['zh', '/zh/cookbook/autoregressive_models/qwen/qwen3/', 'CookBook'],
		['zh', '/zh/hardware/ascend_npu/', 'Hardware'],
	]) {
		const sidebar = makeSidebar(locale, pathname);
		const homePathname = getHomePathname(locale);

		assert.equal(getActiveSection(sidebar, pathname, homePathname)?.label, expected, pathname);
	}
});

test('pages missing from the sidebar join the tab sharing the longest path prefix', () => {
	const homePathname = getHomePathname('en');
	const sidebar = makeSidebar('en');

	assert.equal(
		getActiveSection(sidebar, '/en/dev_guide/native_extensions/', homePathname)?.label,
		'Developer Guide',
	);
	assert.equal(
		getActiveSection(sidebar, '/en/design/graph_mode_design/', homePathname)?.label,
		'Developer Guide',
	);
	assert.equal(
		getActiveSection(sidebar, '/en/cookbook/autoregressive_models/', homePathname)?.label,
		'CookBook',
	);
	// A lone shared locale prefix must not assign a page to the first tab.
	assert.equal(getActiveSection(sidebar, '/en/unknown/page/', homePathname), undefined);
});

test('the docs home and the localized root stay outside the tabs', () => {
	assert.equal(
		getActiveSection(makeSidebar('en', '/en/'), '/en/', getHomePathname('en')),
		undefined,
	);
	assert.equal(
		getActiveSection(makeSidebar('zh', '/zh/'), '/zh/', getHomePathname('zh')),
		undefined,
	);
});

test('a tab that is a single page still resolves', () => {
	const pathname = '/en/cli_reference/';
	const activeSection = getActiveSection(makeSidebar('en', pathname), pathname, getHomePathname('en'));

	assert.equal(activeSection?.label, 'CLI Reference');
	assert.equal(activeSection?.type, 'link');
});

test('tabs list every section except the home link and mark the active one', () => {
	const pathname = '/en/hardware/ascend_npu/';
	const homePathname = getHomePathname('en');
	const sidebar = makeSidebar('en', pathname);
	const activeSection = getActiveSection(sidebar, pathname, homePathname);
	const tabs = getSidebarTabs(sidebar, activeSection, homePathname);

	assert.deepEqual(
		tabs.map((tab) => tab.label),
		['Getting Started', 'Hardware', 'User Guide', 'CookBook', 'Developer Guide', 'CLI Reference'],
	);
	assert.deepEqual(
		tabs.map((tab) => tab.isCurrent),
		[false, true, false, false, false, false],
	);
	// A tab lands on the first page listed for its section.
	assert.equal(tabs[0]?.href, '/en/getting_started/quick_start/');
});
