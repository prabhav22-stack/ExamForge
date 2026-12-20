import {test} from "node:test";
import assert from "node:assert/strict";
import {allocate} from "../apps/web/src/app/syllabus/paperPlan.ts";

const report = {
  penalty: -1/3,
  forecast: {unit: {
    A: {expected: 4, historical: 1}, B: {expected: 2.5, historical: 3},
    C: {expected: 9, historical: 9}
  }},
  mastery: {unit: {
    A: {attempts: 5, shrunk_mastery: .5, ci_high_80: .8},
    B: {attempts: 3, shrunk_mastery: .5, ci_high_80: .7},
    C: {attempts: 0, shrunk_mastery: .5, ci_high_80: .8}
  }}
};

test("respects budget, filters and declining marginal marks", () => {
  const plan = allocate(report,"unit",["A","B","C"],3,.5,false,false);
  assert.equal(plan.get("A").hours, 2);
  assert.equal(plan.get("B").hours, 1);
  assert.equal(plan.get("A").marks, 2);
  assert.ok(!plan.has("C"));
  assert.equal(allocate(report,"unit",["C"],1,.5,false,false).size,0);
  assert.equal(allocate(report,"unit",["C"],1,.5,false,true).get("C").hours,1);
});

test("conservative assumptions change the best next hour", () => {
  const plan = allocate(report,"unit",["A","B"],1,.15,true,false);
  assert.equal(plan.get("B").hours,1);
});
