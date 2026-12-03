export function externalUrl(value: string): string | null {
  if (value.length > 2048 || /[\s\x00-\x1f<>"\\]/.test(value)) return null;
  try {
    const url = new URL(value);
    return ["https:", "http:"].includes(url.protocol) && !url.username && !url.password ? url.href : null;
  } catch {
    return null;
  }
}
