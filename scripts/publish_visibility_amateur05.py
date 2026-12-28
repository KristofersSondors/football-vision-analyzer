"""Publish fifth 100-frame visual pass as drafts for human verification."""
import publish_visibility_amateur01 as p

p.SOURCE=p.ROOT/'data/annotations/review-1000-20260928/amateur-05'
p.DEST=p.ROOT/'data/annotations/review-1000-20260928/amateur-05-visual-v2'
p.INSPECTION=p.ROOT/'outputs/review-1000-20260928/visibility-amateur-05/inspected-candidates.json'
p.GROUPS={
 'visible_clear':[4,11,21,22,27,34,46,49,51,59,71],
 'visible_blurred':[2,3,5,6,18,28,30,32,33,35,40,47,57,60,61,64,67,72,74,83,87,90,92,100],
 'visible_partial':[19,20,23,31,37,44,48,50,68,69,73,76,78,88,93],
}
p.UNCERTAIN={
 1:'Object near goal; active ball identity uncertain',
 8:'Suggestion overlaps white player; ball identity uncertain',
 10:'Object near bench outside pitch; likely spare ball',
 15:'Official holding ball near bench; active ball identity uncertain',
 16:'Official holding ball near bench; active ball identity uncertain',
 36:'Object near goal and raised hands; active ball identity uncertain',
 39:'Object near keeper and goal; active ball identity uncertain',
 41:'White streak near player; ball identity uncertain',
 43:'Object off pitch near fence; active ball identity uncertain',
 53:'Object behind goal; active ball identity uncertain',
 54:'Object behind goal; active ball identity uncertain',
 55:'Object behind goal; active ball identity uncertain',
 62:'Object behind goal; active ball identity uncertain',
 75:'Suggestion overlaps players boots; ball identity uncertain',
 80:'Suggestion appears to be sideline equipment',
 94:'Object behind goal; active ball identity uncertain',
 96:'Object behind goal; active ball identity uncertain',
 97:'Object behind goal; active ball identity uncertain',
}
if __name__=='__main__':p.main()
