(() => {
  const viewer = document.querySelector('#image-viewer');
  if (!viewer || typeof viewer.showModal !== 'function') return;

  const image = viewer.querySelector('img');
  const close = document.querySelector('#image-viewer-close');
  let opener;
  let outsidePointerDown = false;

  document.querySelectorAll('[data-preview-src], a[href$=".png"], a[href$=".svg"]').forEach(link => {
    link.setAttribute('aria-haspopup', 'dialog');
    link.setAttribute('aria-controls', viewer.id);
    link.addEventListener('click', event => {
      if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      opener = link;
      const figure = link.closest('figure');
      const thumbnail = link.querySelector('img') || figure?.querySelector('img');
      viewer.setAttribute('aria-label', link.dataset.previewTitle || figure?.closest('section')?.querySelector('h2')?.textContent || 'Experimental results');
      image.alt = thumbnail?.alt || 'Full experimental results comparing inference-only models and CASE variants across twelve benchmarks.';
      image.src = link.dataset.previewSrc || link.href;
      document.documentElement.classList.add('image-viewer-open');
      viewer.showModal();
      close.focus({ preventScroll: true });
    });
  });

  image.addEventListener('error', () => {
    image.alt = 'The image could not be loaded. Close the preview and try again.';
  });
  close.addEventListener('click', () => viewer.close());
  viewer.addEventListener('keydown', event => {
    if (event.key !== 'Tab') return;
    event.preventDefault();
    close.focus();
  });

  function outside(event) {
    const box = viewer.getBoundingClientRect();
    return event.clientX < box.left || event.clientX > box.right || event.clientY < box.top || event.clientY > box.bottom;
  }
  viewer.addEventListener('pointerdown', event => { outsidePointerDown = event.target === viewer && outside(event); });
  viewer.addEventListener('click', event => {
    if (outsidePointerDown && outside(event)) viewer.close();
    outsidePointerDown = false;
  });
  viewer.addEventListener('close', () => {
    document.documentElement.classList.remove('image-viewer-open');
    opener?.focus({ preventScroll: true });
  });
})();
