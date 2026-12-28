"""Publish third 100-frame visual pass as drafts for human verification."""
import publish_visibility_amateur01 as p

p.SOURCE=p.ROOT/'data/annotations/review-1000-20260928/amateur-03'
p.DEST=p.ROOT/'data/annotations/review-1000-20260928/amateur-03-visual-v2'
p.INSPECTION=p.ROOT/'outputs/review-1000-20260928/visibility-amateur-03/inspected-candidates.json'
p.GROUPS={
 'visible_clear':[3,4,10,12,13,16,19,20,21,29,32,34,48,51,56,63,65,70,80,96,97,99,100],
 'visible_blurred':[14,15,25,36,39,41,45,50,71,73,75,81,83,90,92,98],
 'visible_partial':[2,5,6,11,17,22,23,24,26,27,31,38,44,46,49,64,66,67,69,72,78,84,88,91],
}
p.UNCERTAIN={
 7:'Ball identity or draft box uncertain near player',
 9:'Background object near fence, not the active ball',
 30:'Object near player and fence, active ball identity uncertain',
 33:'Suggestion near referee leg; ball versus boot uncertain',
 35:'Suggestion appears to be a boot',
 42:'Suggestion appears to be player leg or boot',
 43:'Object behind goalpost; active ball identity uncertain',
 47:'Object behind goal; active ball identity uncertain',
 54:'Object near touchline official; active ball identity uncertain',
 60:'Spare ball on bench or sideline',
 62:'Object behind goal; active ball identity uncertain',
 76:'Crowded goalmouth object; active ball identity uncertain',
 77:'Object outside pitch near corner flag; active ball identity uncertain',
 85:'Suggestion appears to be player boots',
 87:'Suggestion appears to be building feature',
 95:'Suggestion appears to be player boot or motion streak',
}
if __name__=='__main__':p.main()
