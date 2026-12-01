# xLLM Documentation

[English](./README.md) | [简体中文](./README_zh.md)

This repository contains the Astro + Starlight documentation site for
[xLLM](https://github.com/xLLM-AI/xllm), an LLM inference framework for
high-performance serving on domestic AI accelerators.

The site is built with Starlight and `starlight-theme-rapide`. It includes a
custom header, bilingual navigation, a page-level `Copy page` action for
copying documentation content as Markdown, and a floating `Report issue`
button in the bottom-right corner that opens a prefilled GitHub issue for the
current page.

Each top-level `sidebar` entry becomes a tab in the header, and the left
sidebar only lists the pages of the active tab. The tabs are repeated at the
top of the mobile menu because the header tabs are hidden on small screens.
The User Guide, CookBook, and Developer Guide tabs start with an `Overview`
page that introduces the section and links to its pages.
The docs home page is a landing page: it belongs to no tab and uses Starlight's
`splash` template injected for it in `src/content.config.ts`, so it renders
without a sidebar or table of contents and its content is centered.

## Documentation Structure

The documentation is maintained in two parallel language trees:

- English: `src/content/docs/en`
- Simplified Chinese: `src/content/docs/zh`

The root path redirects to the English documentation:

- `/` redirects to `/en/`
- `/en/` serves the English documentation
- `/zh/` serves the Simplified Chinese documentation

When adding or moving pages, keep matching relative paths in both language
trees so Starlight can switch between languages for the same topic.

## Project Layout

```text
.
├── astro.config.mjs          # Starlight, locale, sidebar, and component config
├── package.json              # npm scripts and dependencies
├── src/
│   ├── assets/               # Site-level assets such as the logo
│   ├── components/           # Starlight component overrides
│   ├── content/
│   │   └── docs/
│   │       ├── en/           # English documentation
│   │       ├── zh/           # Simplified Chinese documentation
│   │       └── assets/       # Documentation images and diagrams
│   ├── pages/index.astro     # Redirect from / to /en/
│   └── styles/theme.css      # Project theme customizations
└── public/                   # Static public assets
```

## Local Development

Install dependencies:

```sh
npm install
```

Start the local development server:

```sh
npm run dev
```

Build the production site:

```sh
npm run build
```

Preview the production build:

```sh
npm run preview
```

## Editing Documentation

The English and Chinese `index.md` files are relative symlinks to the repository's
`README.md` and `README_zh.md`. Edit those READMEs to update the homepages. The docs
loader supplies homepage metadata, and a Markdown plugin adapts links and images.

- Put user-facing content under `src/content/docs/en` and
  `src/content/docs/zh`.
- Keep English and Chinese files aligned by path when a page exists in both
  languages.
- Store shared documentation images in `src/content/docs/assets`.
- Update the `sidebar` section in `astro.config.mjs` when adding new sections
  that should appear in navigation. Top-level entries are tabs; a page missing
  from the sidebar still joins the tab sharing the longest URL prefix with it.
- Run `npm run build` before submitting changes to catch broken routes,
  frontmatter errors, and Starlight content issues.

## Related Repository

- xLLM source code: <https://github.com/xLLM-AI/xllm>
