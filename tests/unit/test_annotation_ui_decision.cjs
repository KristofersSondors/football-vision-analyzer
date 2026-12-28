const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const source = fs.readFileSync(path.join(__dirname, '../../frontend/annotation-review/app.js'), 'utf8');
const html = fs.readFileSync(path.join(__dirname, '../../frontend/annotation-review/index.html'), 'utf8');
function fn(name) {
  const start = source.indexOf(`function ${name}(`);
  const end = source.indexOf('\nfunction ', start + 1);
  return source.slice(start, end < 0 ? source.length : end);
}
const context = vm.createContext({assert});
vm.runInContext(source.slice(source.indexOf('const VISIBLE_STATES'), source.indexOf('const COLORS')) + `
const state = {draft:{visibility:'visible_unspecified',bbox:[10,10,8,8]}};
const elements = {reviewCanvas:{width:100,height:100}};
function validBoxArray(box) { return Array.isArray(box) && box.length === 4 && box.every(Number.isFinite); }
function currentItem() { return {width:100,height:100}; }
` + fn('validateDraft') + `
assert.equal(VISIBILITY_LABELS.visible_unspecified, 'Visible ball');
assert.ok(VISIBLE_STATES.has('visible_unspecified'));
assert.ok(!validateDraft());
state.draft.bbox=null;
assert.match(validateDraft(), /needs a tight box/);
state.draft={visibility:null,bbox:null};
assert.match(validateDraft(), /Choose what happened/);
`, context);
assert.match(html, /data-visibility="visible_unspecified"/);
console.log('Visible-ball draft can save; missing box and undecided frames remain blocked.');
