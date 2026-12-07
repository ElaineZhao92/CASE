# Project Website

Edit `index.html` for content and `styles.css` for presentation. This is an English-language static site with no build step or external JavaScript dependencies. It includes the project overview, competence-boundary motivation, CASE workflow, experimental results, and research resources.

Figures are referenced directly from the repository's shared `../assets/` directory. Update the originals there; no duplicate images are maintained under `webpage/`.

The Strategy analysis subsection summarizes the paper's filtering rules, training dynamics, and generation ablations. Its review images are PDF screenshot crops stored as `assets/strategy-filtering.png`, `assets/strategy-training-dynamics.png`, and `assets/strategy-generation-ablation.png` at the repository root. Their source pages and crop coordinates are recorded in `assets/strategy-figures.json`. Replace these files with higher-resolution versions using the same names; if their aspect ratios change, update the HTML image dimensions too.

The full HTML results table contains 11 inference-only models and 9 CASE variants across all 12 benchmarks, with the supplied gains versus the base student. Keep its values aligned with the paper's results table. APPS, LiveCodeBench, and BigCodeBench are used in the curriculum's validation loop; the other nine benchmarks are out of domain. The headline mean gain follows the README's reported value.

`results.js` adds row and column highlighting, touch selection, arrow-key navigation, and a gain visibility toggle. Table content remains readable without JavaScript. The header and model column stay visible while scrolling.

`image-viewer.js` opens figures and their full-size links in a minimal, image-sized overlay against a translucent dark backdrop. Use the close icon, Esc, or a click outside the image frame to return to the same reading position. Without JavaScript, the links still open the original images.

To preview locally, run `python3 -m http.server 8000` from the repository root and open `http://localhost:8000/webpage/`.

The Citation section currently contains `TBD`. Replace the text inside `<code id="citation-text">` in `index.html` with the final BibTeX and update the introductory sentence when it is available. `citation.js` copies the displayed text, including its line breaks, and reports success or failure. No JavaScript change is needed when replacing the placeholder.

To deploy after pushing this folder to GitHub:

1. Open the repository's **Settings → Pages**.
2. Under **Build and deployment → Source**, select **GitHub Actions**.
3. Push a change under `webpage/` or `assets/` to `main`, or manually run **Deploy webpage to GitHub Pages** from the Actions tab.
4. Use the website URL shown by GitHub Pages once deployment completes.

The workflow in `.github/workflows/deploy-pages.yml` packages the webpage files and shared root `assets/` into a temporary deployment artifact. It adjusts `../assets/` references in the packaged HTML to `assets/` because the published homepage sits at the site root. Source files remain unchanged, and the project homepage URL stays the same.

See the [GitHub Pages publishing guide](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site).
