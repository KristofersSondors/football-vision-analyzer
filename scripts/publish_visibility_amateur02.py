"""Publish the second bounded visual pass; never mark drafts human-reviewed."""
import publish_visibility_amateur01 as p

p.SOURCE=p.ROOT/'data/annotations/review-1000-20260928/amateur-02'
p.DEST=p.ROOT/'data/annotations/review-1000-20260928/amateur-02-visual-v2'
p.INSPECTION=p.ROOT/'outputs/review-1000-20260928/visibility-amateur-02/inspected-candidates.json'
p.GROUPS={
 'visible_clear':[6,13,16,17,18,24,27,38,41,46,48,50,52,58,59,61,62,63,65,71,72,75,77,81,84,85,89,91,93,94,95,97],
 'visible_blurred':[4,14,39,43,55,57,64,66,69,73,76,78,82,83,86,90,99],
 'visible_partial':[5,10,11,19,20,21,26,40,44,45,60,70,92,96],
}
p.UNCERTAIN={
 7:'Distant object near keeper/fence; identity uncertain',
 29:'Suggestion appears to be boot/leg; ball not confidently identified',
 30:'Suggestion appears to be boot/leg; ball not confidently identified',
 51:'Suggestion is a background car wheel',
 53:'Suggestion overlaps boot; identity uncertain',
 67:'Suggestion appears to be white jersey',
 80:'Suggestion overlaps boots/legs; identity uncertain',
 87:'Object behind goalpost; active ball identity uncertain',
}
if __name__=='__main__':p.main()
