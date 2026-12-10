# The project website

The landing page lives in `site/` on the `cpu-website` branch. It is static HTML and CSS: no build step, no scripts, no external fonts or trackers.

## Deploy on Cloudflare Pages

1. Cloudflare dashboard: Workers & Pages, Create, Pages, Connect to Git, choose this repository.
2. Production branch: `cpu-website`.
3. Build command: none (leave empty). Build output directory: `site`.
4. Save and deploy. `site/_headers` sets a strict content security policy and other security headers.

## Edit

Change `site/index.html` and `site/styles.css`. Every number on the page comes from the README or a paper; when a result changes, change it in both places.
