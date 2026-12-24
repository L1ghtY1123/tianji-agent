import { SUCCESS_STATUSES } from '../../shared/failure-report.js';
import { conciseName, formatDate, formatSize, RESULT_NAMES } from './archive-display.js';

export function createLibraryList({ state, byId, element, document, openRun, clearDeletedReplay }) {
  function filteredExperiments() {
    const query = byId('experiment-search').value.trim().toLocaleLowerCase();
    return state.experiments.filter(item => (!state.folder || item.folder === state.folder)
      && [item.display_name, item.name, item.instruction, item.relative_directory, item.folder_label, item.id]
        .join(' ').toLocaleLowerCase().includes(query));
  }

  function canDelete(item) {
    return !item.busy && item.finalized !== false && item.status !== 'running'
      && !['recording', 'encoding', 'pending', 'queued'].includes(item.video_status);
  }

  function renderSelectionControls() {
    const available = filteredExperiments().filter(canDelete);
    const count = available.filter(item => state.selectedRunIds.has(item.id)).length;
    const all = byId('select-all-experiments');
    all.checked = available.length > 0 && count === available.length;
    all.indeterminate = count > 0 && count < available.length;
    all.disabled = state.mutating || available.length === 0;
    byId('selected-count').textContent = `已选 ${state.selectedRunIds.size} 条`;
    byId('delete-selected').disabled = state.mutating || state.selectedRunIds.size === 0;
    byId('delete-selected').textContent = state.deletionProgress ? `删除中 ${state.deletionProgress}` : '删除所选';
    byId('clear-selection').disabled = state.mutating || state.selectedRunIds.size === 0;
    byId('experiment-search').disabled = state.mutating;
    byId('refresh-list').disabled = state.mutating;
  }

  function renderFolders() {
    const nav = byId('experiment-folders');
    const focused = nav.contains(document.activeElement) ? document.activeElement.dataset.folder : null;
    nav.replaceChildren();
    const heading = element('div', 'lab-folder-heading');
    heading.append(element('span', '', '成功 / 已结束'), element('span', '', '成功率'));
    nav.append(heading);
    const choices = [{ key: '', label: '全部实验' }, ...state.folders];
    for (const { key, label } of choices) {
      const records = key ? state.experiments.filter(item => item.folder === key) : state.experiments;
      const ended = records.filter(item => item.finalized && item.status !== 'running');
      const successes = ended.filter(item => SUCCESS_STATUSES.has(item.status)).length;
      const rate = ended.length ? successes / ended.length : null;
      const percent = rate === null ? '—' : (rate * 100).toLocaleString('zh-CN', {maximumFractionDigits: 1}) + '%';
      const btn = element('button', 'lab-folder');
      btn.type = 'button';
      btn.dataset.folder = key;
      btn.disabled = state.mutating;
      btn.setAttribute('aria-pressed', String(state.folder === key));
      btn.title = `${label} · 共 ${records.length} 条，已结束 ${ended.length} 条，成功 ${successes} 条`;
      btn.setAttribute('aria-label', btn.title + (ended.length ? '，成功率 ' + percent : '，暂无成功率'));
      const track = element('span', 'lab-folder-track');
      track.style.setProperty('--success', `${(rate ?? 0) * 100}%`);
      const score = element('span', 'lab-folder-score', ended.length ? `${successes} / ${ended.length}` : '0 条');
      btn.append(element('span', 'lab-folder-name', label), element('strong', 'lab-folder-rate', percent), track, score);
      btn.addEventListener('click', () => {
        if (state.folder === key || state.mutating) return;
        state.folder = key;
        state.selectedRunIds.clear();
        const visible = filteredExperiments();
        if (state.runId && !visible.some(item => item.id === state.runId)) clearDeletedReplay();
        renderList();
        if (!state.runId && visible.length) openRun(visible[0].id);
      });
      nav.append(btn);
      if (focused === key) btn.focus({preventScroll:true});
    }
  }

  function renderList() {
    renderFolders();
    const query = byId('experiment-search').value.trim();
    const filtered = filteredExperiments();
    const eligible = new Set(filtered.filter(canDelete).map(item => item.id));
    for (const id of state.selectedRunIds) if (!eligible.has(id)) state.selectedRunIds.delete(id);
    byId('experiment-count').textContent = `${filtered.length} 条记录${query ? ` / 共 ${state.experiments.length} 条` : ''}`;
    const list = byId('experiment-list');
    list.replaceChildren();
    for (const item of filtered) {
      const row = element('div', 'experiment-row');
      const checkbox = element('input');
      checkbox.type = 'checkbox';
      checkbox.setAttribute('data-select-run', item.id);
      checkbox.setAttribute('aria-label', `选择实验 ${conciseName(item)} · ${item.id}`);
      checkbox.checked = state.selectedRunIds.has(item.id);
      checkbox.disabled = state.mutating || !canDelete(item);
      if (!canDelete(item)) checkbox.title = '实验正在录制或编码，完成后可删除';
      checkbox.addEventListener('change', () => {
        if (state.mutating || !canDelete(item)) return;
        if (checkbox.checked) state.selectedRunIds.add(item.id);
        else state.selectedRunIds.delete(item.id);
        renderSelectionControls();
      });
      const button = element('button', 'experiment-item');
      button.type = 'button';
      button.disabled = state.mutating;
      button.setAttribute('aria-current', String(state.runId === item.id));
      button.append(element('strong', '', conciseName(item)));
      button.append(element('span', 'archive-filename', item.directory_name || formatDate(item.created_at)));
      const status = item.deletion_pending ? '删除未完成，可重试' : `${RESULT_NAMES[item.status] ?? item.status ?? '状态未提供'}${item.retention === 'pending' ? ' · 待保存' : ''}`;
      button.append(element('span', `result ${item.status ?? ''}`, status));
      button.title = `${conciseName(item)} · ${item.relative_directory || ''} · ${formatSize(item.size_bytes)}`;
      button.addEventListener('click', () => { if (item.id !== state.runId) openRun(item.id); });
      row.append(checkbox, button);
      list.append(row);
    }
    if (!filtered.length) list.append(element('p', 'muted', query ? '没有匹配的实验。' : state.folder ? '这个文件夹里还没有实验。' : '暂无实验记录。'));
    renderSelectionControls();
  }

  return { filteredExperiments, canDelete, renderSelectionControls, renderList };
}
