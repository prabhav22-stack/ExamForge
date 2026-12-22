import { test } from "node:test";
import assert from "node:assert/strict";
import { api } from "../apps/web/src/lib/api.ts";
import { countMatches, wholeNumber, clockLabel } from "../apps/web/src/lib/practicePlan.ts";

test("combined filters intersect while selections within one filter are alternatives", () => {
  const rows = [
    ["science", "physics", "heat", "70th", 8, 2],
    ["science", "physics", "heat", "69th", 3, 1],
    ["science", "biology", "plants", "70th", 5, 3],
    ["history", "modern", "press", "70th", 9, 0],
  ];
  assert.equal(countMatches(rows, [], [], [], "All", false), 25);
  assert.equal(countMatches(rows, ["science"], ["physics", "biology"], [], "70th", true), 5);
  assert.equal(countMatches(rows, ["science"], ["physics"], ["plants"], "ALL", false), 0);
  assert.equal(countMatches(rows, [], [], ["heat"], "69TH", false), 3);
  assert.equal(countMatches([["history", "modern", "press", "easy", 5, 0]], [], [], [], "Easy", false), 5);
});

test("custom sizes reject invalid and fractional input and retain exact seconds", () => {
  for (const value of ["", "-1", "1.5", "0", "151", "1e2", "   "]) {
    assert.equal(wholeNumber(value, 150), 0);
  }
  assert.equal(wholeNumber("150", 150), 150);
  assert.equal(clockLabel(600), "10 min");
  assert.equal(clockLabel(13 * 48), "10 min 24 sec");
});

test("a late read cannot undo a save, and the shared catalogue survives", async t => {
  const storage = new Map();
  globalThis.window = { localStorage: {
    getItem: key => storage.get(key),
    setItem: (key, data) => storage.set(key, data),
    removeItem: key => storage.delete(key),
  }};
  t.after(() => { delete globalThis.window; });
  const pending = Promise.withResolvers();
  let catalogues = 0, overviews = 0;
  t.mock.method(globalThis, "fetch", async path => {
    if (path.endsWith("/filters")) return Response.json({ id: ++catalogues });
    if (path.endsWith("/overview")) {
      if (++overviews === 1) return pending.promise;
      return Response.json({ current: true });
    }
    return Response.json({ saved: true });
  });
  const old = api.getOverview();
  const filters = api.getPracticeFilters();
  await api.saveDraft({});
  assert.deepEqual(await api.getOverview(), { current: true });
  pending.resolve(Response.json({ current: false }));
  await old;
  assert.deepEqual(await api.getOverview(), { current: true });
  assert.deepEqual(api.getCachedOverview(), { current: true });
  assert.equal(overviews, 2);
  assert.deepEqual(await api.getPracticeFilters(), await filters);
  assert.equal(catalogues, 1);
  storage.set("examforge.swr.overview", JSON.stringify({ ts: 1, data: { current: false } }));
  assert.equal(api.getCachedOverview(), null);
});
