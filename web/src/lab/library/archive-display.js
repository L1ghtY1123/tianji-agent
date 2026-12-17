export const RESULT_NAMES = { running: '执行中', completed: '完成', complete: '完成', succeeded: '成功', success: '成功', partial_success: '部分完成', needs_attention: '结果待确认', failed: '失败', error: '失败', cancelled: '已取消', canceled: '已取消', interrupted: '记录已中断', stopped: '已停止', unknown: '结果待确认' };

export function formatSize(bytes) {
  if (!Number.isFinite(bytes)) return '大小未提供';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 ** 3) return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
  return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
}

export function formatDate(value) {
  const date = new Date(value);
  return Number.isFinite(date.getTime()) ? date.toLocaleString('zh-CN', { hour12: false }) : '时间未提供';
}

export function conciseName(manifest) {
  if (manifest.display_name) return manifest.display_name;
  const task = manifest.instruction?.match(/(?:^|\n)\s*任务\s*[：:]\s*([^。；\n]+)/u)?.[1]?.trim();
  if (task) return task;
  const name = manifest.name || '未命名实验';
  if (name !== manifest.instruction || name.length <= 42) return name;
  return name.split(/[。；\n]/u).find(part => part.trim())?.trim() || '机器人任务实验';
}
