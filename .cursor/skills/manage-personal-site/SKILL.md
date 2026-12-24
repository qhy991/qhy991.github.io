---
name: manage-personal-site
description: Maintain Haiyan Qin's academic homepage. Use when adding or editing notes, publications, projects, covers, figures, navigation, or the Jekyll build for this site.
---

# Manage the personal site

This repository is the source for Haiyan Qin's academic homepage. Keep the existing visual system, and change only what the request needs.

## Site map

- `index.html`: home, latest signals, selected work
- `about.html`, `portfolio.html`, `publications.html`, `blog.html`
- `_posts/`: Jekyll notes. Permalink is `/:year/:month/:day/:title/`
- `_layouts/post.html`: article layout
- `assets/css/home.css`, `assets/css/page.css`, `assets/js/home.js`, `assets/js/pages.js`
- `research/`: standalone research pages such as VerInf and EngineTailor
- `cv/`: English and Chinese CV PDFs
- `dist/`: static build for hosts that do not run Jekyll

Live site: `https://qhy991.github.io`

## Before editing

1. Read the page or post being changed, plus any card that links to it.
2. Keep claims tied to text already on the site or in the note. Do not invent papers, speeds, venues, or star counts.
3. Prefer WebP for photographic covers and SVG for diagrams with exact labels.
4. Do not restore `mix-blend-mode: multiply` on the portrait. It tints the face green against the blue frame.

## Add or update a note

1. Create `_posts/YYYY-MM-DD-slug.md` with front matter:
   - `layout: post`
   - `title`, `date`, `author: Haiyan Qin`
   - `tags`, `reading_time`, `excerpt`
   - `cover_image: /assets/...`
   - `lang` and `translation` when a second language edition exists
2. Give the note its own cover. Do not reuse a generic project image or another post's cover.
3. Put one readable diagram in the article when the note explains a mechanism. Labels must match the note.
4. Add a Notes card in `blog.html`. If the note is current, add it to Latest signals on `index.html`.
5. For a bilingual pair, publish both files, set `translation` on each, and lead listings with the English edition.

## Covers and figures

- Cover files live in `assets/` and are referenced from front matter and `blog.html`.
- Check every generated cover for misspelled or garbled text before using it.
- Square covers are shown with `object-fit: contain`, so titles baked into the image must stay inside the frame.
- Article figures use paths that start with `/assets/`.
- After replacing a PNG, update every reference and keep `assets/og.png` as the social image.

## Pages that list content

When a publication, project, or note changes, update every surface that repeats it:

- Home latest signals and selected work
- Notes cards and featured notes
- Publications list and research previews
- About milestones, if the change is a public milestone

## Build and check

```bash
jekyll build --destination dist
```

Then serve `dist/` and check:

- The changed page on desktop and a narrow mobile width
- Notes cards and the article cover
- Any search or filter the change touches
- That new images return successfully

Jekyll needs `jekyll-feed` and `jekyll-sitemap`. Source pages such as `index.html` and `blog.html` contain Liquid, so preview the built `dist/` output.

## Do not

- Push to the live GitHub Pages repository unless the user asks
- Commit `assets/js/visitor-map-config.js`
- Change the portrait into a different person or style unless the user asks
- Add a cover whose lettering is wrong
