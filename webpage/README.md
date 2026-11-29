# Project Website

Edit `index.html` to update the webpage. This is a static site with no build step.

To deploy after pushing this folder to GitHub:

1. Open the repository's **Settings → Pages**.
2. Under **Build and deployment → Source**, select **GitHub Actions**.
3. Push a change under `webpage/` to `main`, or manually run **Deploy webpage to GitHub Pages** from the Actions tab.
4. Use the website URL shown by GitHub Pages once deployment completes.

The workflow in `.github/workflows/deploy-pages.yml` publishes only `webpage/`.

See the [GitHub Pages publishing guide](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site).
