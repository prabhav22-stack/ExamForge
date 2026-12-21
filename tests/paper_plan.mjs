import {test} from "node:test";
import assert from "node:assert/strict";
import {allocate, studyPlan} from "../apps/web/src/app/syllabus/paperPlan.ts";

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

test("the penalty applies only to penalized misses, and effort changes the next hour", () => {
  const study = structuredClone(report);
  study.mastery.unit.A.penalized_rate = 0;
  study.mastery.unit.B.penalized_rate = 1;
  study.forecast.unit.A.historical = 3;
  const plan = allocate(study, "unit", ["A", "B"], 2, .5, false, false);
  assert.equal(plan.get("A").marks, .75);
  assert.equal(plan.get("B").marks, 1);
  const faster = allocate(study, "unit", ["A", "B"], 1, .25, false, false,
    {effort:{A:"Small", B:"Large"}});
  assert.equal(faster.get("A").marks, .75);
  study.mastery.unit.A.penalized_rate = .5;
  assert.equal(allocate(study, "unit", ["A"], 1, .5, false, false).get("A").marks, .875);
});

test("cutoff planning keeps unselected topics and unit residuals in every paper", () => {
  const data = structuredClone(report);
  data.static_choice = "mean";
  data.parents = {X:"A"};
  data.forecast.subtopic = {X:data.forecast.unit.A};
  data.mastery.subtopic = {X:data.mastery.unit.A};
  const column = values => btoa(String.fromCharCode(...values));
  data.scenarios = {
    unit:{A:column([20,30]), B:column([130,120])},
    subtopic:{X:column([12,23])}
  };
  const units = studyPlan(data,"unit",["A","B"],3,.15,false,false,{target:60});
  const topics = studyPlan(data,"subtopic",["X"],3,.15,false,false,{target:60});
  assert.ok(Math.abs(units.before-topics.before)<1e-12);
  assert.ok(topics.after > topics.before && topics.after <= 1);
  assert.equal(topics.plan.get("X").hours,3);
  assert.equal(units.before,studyPlan(data,"unit",["B"],0,.15,false,false,{target:60}).before);
});

test("cutoff mode can prefer a smaller gain on papers close to the target", () => {
  const data = structuredClone(report);
  const column = values => btoa(String.fromCharCode(...values));
  data.scenarios = {unit:{A:column([20,0]), B:column([0,16]), C:column([130,134])}};
  for (const [key, p, count] of [["A",.1,10],["B",.55,8],["C",.7,132]]) {
    data.mastery.unit[key].shrunk_mastery = p;
    data.mastery.unit[key].penalized_rate = 0;
    data.forecast.unit[key].historical = count;
  }
  assert.ok(allocate(data,"unit",["A","B"],1,.25,false,false).has("A"));
  assert.ok(allocate(data,"unit",["A","B"],1,.25,false,false,{target:105}).has("B"));
});

test("unclassified slots retain the unseen baseline without a study boost", () => {
  const data = structuredClone(report);
  const column = value => btoa(String.fromCharCode(value));
  data.scenarios = {unit:{A:column(135)}};
  data.mastery.unit.A.penalized_rate = 0;
  const missing = studyPlan(data, "unit", ["A"], 0, .15, false, false, {target:75});
  assert.ok(Math.abs(missing.before - .5) < 1e-6);
  assert.equal(missing.before, missing.after);
});
