import fs from "node:fs";
import assert from "node:assert/strict";
import {parseCode, parseQuestion} from "../apps/web/src/lib/questionFormat.ts";

const [, , file, ...held] = process.argv;
const rows = JSON.parse(fs.readFileSync(file, "utf8"));
const issues = [];
const totals = {match:0, list:0, plain:0};
for (const [id, stem, options, key] of rows) {
  const q = parseQuestion(stem);
  if (held.includes(id)) continue;
  totals[q.kind]++;
  const choices = options.slice(0,4).map(x => x.trim());
  if (!stem.trim() || choices.includes("") || new Set(choices).size !== 4 ||
      !options["ABCDE".indexOf(key)]) issues.push([id,"missing or duplicate content"]);
  if (q.kind === "match") {
    for (const value of choices) {
      if (/^(none|more than one) of/i.test(value)) continue;
      if (!parseCode(value,q.left,q.right) && !parseCode(value,q.right,q.left))
        issues.push([id,"unreadable code",value]);
    }
  } else if (q.kind === "plain" && (
    /\bmatch (?:list|the|each|column|group|item|following)/i.test(stem) ||
    /(?:^|\s)(?:1\.|\(1\)|i\.|\(i\))\s.+?\s(?:2\.|\(2\)|ii\.|\(ii\))\s/is.test(stem)
  )) issues.push([id,"unparsed list"]);
}
console.log({checked:rows.length, held:held.length, ...totals});
assert.deepEqual(issues,[]);
