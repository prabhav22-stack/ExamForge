import assert from "node:assert/strict";
import test from "node:test";
import {parseQuestion,parseCode} from "../apps/web/src/lib/questionFormat.ts";

test("interleaved instruments and inventors",()=>{
  const q=parseQuestion("Match List-I with List-II? List-I (Instruments) List-II (Inventors) (a) Electric Battery (1) Alexander Volta (b) Dynamo (2) Michael Faraday (c) Gramophone (3) Thomas Alva Edison (d) Safety Lamp (4) Humphry Davy abc d");
  assert.equal(q.kind,"match");
  assert.deepEqual(q.titles,["Instruments","Inventors"]);
  assert.equal(q.columns[1][3],"Humphry Davy");
  assert.equal(q.columns[0][2],"Gramophone");
});

test("recover column names from interleaved OCR",()=>{
  const q=parseQuestion("Match List-I with List-II and select the correct answer from the code given below: List-I (Name of the List-II (Name of the instrument) element measured) (a) Sling Psychrometer 1. Specific Gravity (b) Pedometer 2. Wavelengths of Electromagnetic Radiation (c) Spectrometer 3. Air Humidity (d) Pycnometer 4. Distance Code: abc d");
  assert.deepEqual(q.titles,["Instrument","What it measures"]);
  assert.deepEqual(q.columns[1],["Specific Gravity","Wavelengths of Electromagnetic Radiation","Air Humidity","Distance"]);
});

test("keep the final question separate from the statements",()=>{
  const q=parseQuestion("Consider the following statements- 1. The unit of work is the joule. 2. The unit of power is watt. 3. The unit of energy is the newton. Which of the above statements is/are not correct?");
  assert.equal(q.lines.length,3);
  assert.equal(q.tail,"Which of the above statements is/are not correct?");
  assert.equal(parseQuestion("Dates · Match in order\n1. First\n2. Second").lines.length,2);
});

test("leave incomplete and unrelated lists unchanged",()=>{
  for (const text of ["Consider the following 1. One 3. Three","Match List-I with List-II? (a) A (1) N (b) B", "Consider 1.2 and 2.5"]) {
    assert.deepEqual(parseQuestion(text),{kind:"plain",text});
  }
});

test("QB_ET-5392 preserves Roman labels and separates joined answer pairs",()=>{
  const q=parseQuestion("Match the list given below and list two and give the correct answer. List-1 List-2 a. Audiometer i. Solar radiation b. Photometer ii. Sound intensity c. Pycnometer iii. Light intensity d. Pyrhiliometer iv. Special gravity of liquids");
  assert.deepEqual(q.right,["I","II","III","IV"]);
  assert.deepEqual(q.columns[0],["Audiometer","Photometer","Pycnometer","Pyrheliometer"]);
  assert.equal(q.columns[1][3],"Specific gravity of liquids");
  const codes=["a-ii b-ic-iii d-iv","a-ii b-iii c-iv d-i","a-iii b-iv c-I d-ii","a-iv b-iii c-ii d-i"];
  assert.deepEqual(codes.map(c=>parseCode(c,q.letters,q.right)),[
    ["II","I","III","IV"],["II","III","IV","I"],["III","IV","I","II"],["IV","III","II","I"]
  ]);
  assert.equal(parseCode("a-i b-ii d-iv",q.letters,q.right),null);
});

test("reversed columns, surplus choices, and OCR footers",()=>{
  const q=parseQuestion("Match the following: 1. Aster (a) India 2. Birch (b) Nepal (c) Bhutan Select the correct answer using the code given below – (1) (2) (3) (4)");
  assert.deepEqual(q.left,["1","2"]);
  assert.deepEqual(q.columns[1],["India","Nepal","Bhutan"]);
  assert.deepEqual(parseCode("(b) (a)",q.left,q.right),["B","A"]);
  assert.equal(parseCode("1-C 2-D",q.left,q.right),null);
});

test("retain Roman statement markers and numbers at the end of sentences",()=>{
  const q=parseQuestion("Consider these statements. I. First claim. II. Second claim. Which is correct?");
  assert.deepEqual(q.markers,["I","II"]);
  assert.deepEqual(parseQuestion("Consider the following. 1. It is 25. 2. It is 30.").lines,["It is 25.","It is 30."]);
});
