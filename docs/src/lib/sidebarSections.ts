// Copyright 2026 The xLLM Authors. Licensed under the Apache License, Version 2.0.
import type { StarlightRouteData } from '@astrojs/starlight/route-data';

/** Top-level sidebar entries double as the tabs of the site navigation. */
export type SidebarEntry = StarlightRouteData['sidebar'][number];

/** A top-level sidebar entry rendered as a tab. */
export interface SidebarTab {
	/** Sidebar entry that owns the tab, so callers can look up translated labels. */
	entry: SidebarEntry;
	label: string;
	href: string;
	isCurrent: boolean;
}

/** Matches absolute URLs, which never share a path with the site's own pages. */
const ABSOLUTE_URL_PATTERN = /^[a-z][a-z\d+.-]*:/i;

/** Shared URL segments needed before a page is assigned to a tab by its path. */
const MIN_PREFIX_DEPTH = 2;

/** Docs home pathname for a Starlight locale code; the root locale lives at `/`. */
export function getHomePathname(locale: string | undefined): string {
	return locale ? `/${locale}/` : '/';
}

/** Accessible name of the tab navigation, shared by the header and the mobile menu. */
export function getTabsLabel(locale: string | undefined): string {
	return locale?.startsWith('zh') ? '文档章节' : 'Sections';
}

/** First page of a sidebar entry, which is where a tab click should land. */
export function getFirstHref(entry: SidebarEntry): string | undefined {
	if (entry.type === 'link') return entry.href;

	for (const child of entry.entries) {
		const href = getFirstHref(child);
		if (href) return href;
	}

	return undefined;
}

/**
 * Resolves the tab that owns `pathname`.
 *
 * A page belongs to the tab whose sidebar entry contains it. Pages missing from
 * the sidebar, such as `dev_guide/native_extensions.md`, join the tab sharing the
 * longest URL prefix with them so the sidebar keeps a stable scope instead of
 * falling back to the whole tree.
 */
export function getActiveSection(
	sidebar: SidebarEntry[],
	pathname: string,
	homePathname: string,
): SidebarEntry | undefined {
	const tabs = sidebar.filter((entry) => !isHomeEntry(entry, homePathname));
	const current = tabs.find(containsCurrentPage);
	if (current) return current;

	const pagePath = getPathSegments(pathname);
	let match: { entry: SidebarEntry; depth: number } | undefined;
	for (const entry of tabs) {
		const depth = getPrefixDepth(entry, pagePath);
		if (depth >= MIN_PREFIX_DEPTH && (!match || depth > match.depth)) match = { entry, depth };
	}

	return match?.entry;
}

/**
 * Lists the tabs for the header and the mobile menu. The docs home entry is not
 * a tab because the site title already links to it.
 */
export function getSidebarTabs(
	sidebar: SidebarEntry[],
	activeSection: SidebarEntry | undefined,
	homePathname: string,
): SidebarTab[] {
	const tabs: SidebarTab[] = [];
	for (const entry of sidebar) {
		if (isHomeEntry(entry, homePathname)) continue;

		const href = getFirstHref(entry);
		if (!href) continue;

		tabs.push({ entry, label: entry.label, href, isCurrent: entry === activeSection });
	}

	return tabs;
}

/** Whether the current page is linked somewhere inside the entry. */
function containsCurrentPage(entry: SidebarEntry): boolean {
	if (entry.type === 'link') return entry.isCurrent;

	return entry.entries.some(containsCurrentPage);
}

/** Whether an entry is the docs home link rather than a tab. */
function isHomeEntry(entry: SidebarEntry, homePathname: string): boolean {
	return entry.type === 'link' && getPathname(entry.href) === getPathname(homePathname);
}

/** Longest URL prefix shared by the page and any link of the entry. */
function getPrefixDepth(entry: SidebarEntry, pagePath: string[]): number {
	if (entry.type === 'link') return countSharedSegments(entry.href, pagePath);

	return Math.max(0, ...entry.entries.map((child) => getPrefixDepth(child, pagePath)));
}

function countSharedSegments(href: string, pagePath: string[]): number {
	const linkPath = getPathSegments(href);
	let depth = 0;
	while (depth < linkPath.length && depth < pagePath.length && linkPath[depth] === pagePath[depth]) {
		depth++;
	}

	return depth;
}

/** Splits a sidebar href into path segments, ignoring query, hash, and trailing slash. */
function getPathSegments(href: string): string[] {
	return getPathname(href).split('/').filter(Boolean);
}

/** Path of a sidebar href without its origin when it is an absolute URL. */
function getPathname(href: string): string {
	const pathname = ABSOLUTE_URL_PATTERN.test(href) ? new URL(href).pathname : href;

	return pathname.replace(/[?#].*$/, '').replace(/\/+$/, '');
}
