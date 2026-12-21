// Keep free-form questions out of URLs, referrers and server access logs.
let pending: { id: string; text: string } | undefined;

export function tutorDestination(question: string) {
  const id = Date.now().toString(36);
  pending = { id, text: question.trim() };
  return "/guide?ask=" + id;
}

export function takeQuestion(id: string) {
  if (pending?.id !== id) return "";
  const text = pending.text;
  pending = undefined;
  return text;
}
