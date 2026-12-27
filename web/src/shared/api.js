// Event arrays longer than the live trace limit are sent as {count, first}.
export function summaryItems(value) {
  return Array.isArray(value) ? value : Array.isArray(value?.first) ? value.first : [];
}

export function failureSourceLabel(source) {
  if (source === 'tianji_base') return 'tianji_base 失败';
  if (source === 'task') return '任务失败';
  return '';
}

export async function request(path, body) {
  const response = await fetch(path, {
    method: body === undefined ? 'GET' : 'POST',
    headers: body === undefined ? {} : { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const payload = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = payload?.detail;
    const label = failureSourceLabel(response.headers.get('X-Failure-Source'));
    const message = typeof detail === 'string' ? detail : JSON.stringify(detail ?? `请求失败（HTTP ${response.status}）`);
    throw new Error(label ? [label, message].join(' · ') : message);
  }
  return payload;
}
