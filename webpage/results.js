(() => {
  const table = document.querySelector('#results-table');
  if (!table) return;

  const rows = [...table.rows].filter(row => row.querySelector('[data-col]'));
  const cells = rows.flatMap(row => [...row.querySelectorAll('[data-col]')]);
  const columns = new Map();
  for (const cell of cells) {
    const column = cell.dataset.col;
    if (!columns.has(column)) columns.set(column, []);
    columns.get(column).push(cell);
    cell.tabIndex = -1;
  }
  let tabStop = cells[0];
  tabStop.tabIndex = 0;
  let highlighted = [];

  function highlight(cell) {
    for (const element of highlighted) {
      element.classList.remove('row-highlight', 'column-highlight', 'cell-highlight');
    }
    highlighted = [];
    if (!cell) return;
    const rowCells = [...cell.parentElement.querySelectorAll('[data-col]')];
    const columnCells = columns.get(cell.dataset.col);
    rowCells.forEach(element => element.classList.add('row-highlight'));
    columnCells.forEach(element => element.classList.add('column-highlight'));
    cell.classList.add('cell-highlight');
    highlighted = [...new Set([...rowCells, ...columnCells])];
  }

  function getCell(target) {
    const cell = target.closest('[data-col]');
    return cell && table.contains(cell) ? cell : null;
  }

  function focusCell(cell) {
    tabStop.tabIndex = -1;
    tabStop = cell;
    tabStop.tabIndex = 0;
    cell.focus({ preventScroll: true });
    cell.scrollIntoView({ block: 'nearest', inline: 'nearest', behavior: 'instant' });
  }

  table.addEventListener('pointerover', event => highlight(getCell(event.target)));
  table.addEventListener('pointerleave', () => highlight(getCell(document.activeElement)));
  table.addEventListener('focusin', event => highlight(getCell(event.target)));
  table.addEventListener('focusout', () => highlight(null));
  table.addEventListener('click', event => {
    const cell = getCell(event.target);
    if (cell) focusCell(cell);
  });
  table.addEventListener('keydown', event => {
    const cell = getCell(event.target);
    if (!cell) return;
    if (event.key === 'Escape') {
      cell.blur();
      highlight(null);
      return;
    }
    const moves = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0] };
    const move = moves[event.key];
    if (!move) return;
    event.preventDefault();
    const rowIndex = Math.max(0, Math.min(rows.length - 1, rows.indexOf(cell.parentElement) + move[0]));
    const columnIndex = Math.max(0, Math.min(12, Number(cell.dataset.col) + move[1]));
    focusCell(rows[rowIndex].querySelector(`[data-col="${columnIndex}"]`));
  });

  const gains = document.querySelector('#show-gains');
  gains.closest('label').hidden = false;
  gains.addEventListener('change', () => table.classList.toggle('hide-gains', !gains.checked));
})();
