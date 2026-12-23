import assert from "node:assert/strict";
import test from "node:test";
import {parseQuestion} from "../apps/web/src/lib/questionFormat.ts";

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
