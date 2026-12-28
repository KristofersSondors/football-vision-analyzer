"""Publish fourth 100-frame visual pass as drafts for human verification."""
import publish_visibility_amateur01 as p

p.SOURCE=p.ROOT/'data/annotations/review-1000-20260928/amateur-04'
p.DEST=p.ROOT/'data/annotations/review-1000-20260928/amateur-04-visual-v2'
p.INSPECTION=p.ROOT/'outputs/review-1000-20260928/visibility-amateur-04/inspected-candidates.json'
p.GROUPS={
 'visible_clear':[1,8,9,10,11,14,30,35,38,49,51,52,54,59,76,80,82,93,95],
 'visible_blurred':[2,3,5,6,16,28,31,33,40,45,46,50,55,57,71,73,74,75,78,83,84,85],
 'visible_partial':[4,7,29,36,37,39,44,48,53,56,66,67,79,81,90,97],
}
p.UNCERTAIN={
 12:'Object near goalpost; active ball identity uncertain',
 19:'Object by touchline and player; active ball identity uncertain',
 20:'Object by touchline worker; active ball identity uncertain',
 21:'Object by touchline worker; active ball identity uncertain',
 23:'Object behind goal; active ball identity uncertain',
 24:'Object behind goal; active ball identity uncertain',
 25:'Object behind goal; active ball identity uncertain',
 27:'Object behind goal; active ball identity uncertain',
 34:'Object beside goal and wall; active ball identity uncertain',
 58:'Suggestion appears to be bench equipment or spare ball',
 62:'Suggestion appears to be bench equipment or spare ball',
 63:'Suggestion appears to be bench equipment or spare ball',
 65:'Sideline person carrying ball; active ball identity uncertain',
 70:'Object off pitch near track; active ball identity uncertain',
 77:'Suggestion overlaps players boots; identity uncertain',
 86:'Object resting behind goal; active ball identity uncertain',
 88:'Object resting behind goal; active ball identity uncertain',
 89:'Object resting behind goal; active ball identity uncertain',
 98:'Suggestion appears to be player boot or motion streak',
}
if __name__=='__main__':p.main()
