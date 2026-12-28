"""Apply visually inspected ball extents as unapproved, versioned review drafts.

Rectangles below were read from the raw enlarged crops produced by
inspect_infactory_160.py, not generated from detector confidence. Coordinates
are left/top/right/bottom in each 256-pixel crop, excluding its title bar.
Original source and human corrections remain intact in the original batch.
"""
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
import shutil

from football_vision.training.review import BallAnnotationReviewStore

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/annotations/infactory-research-review-v1/b0558318-3605-4d54-9930-41c77fd4b20a'
TARGET = SOURCE.parent / 'b0558318-visual-review-v2'

# All source frames were inspected in full-frame sheets and raw crop sheets.
# Preserve the full visible blur envelope, rather than boxing only its bright core.
RECTS = {
    13:(116,120,174,174),14:(116,120,174,174),15:(116,120,174,174),16:(116,120,174,174),
    17:(116,120,174,174),18:(116,120,174,174),19:(105,113,164,164),20:(105,113,164,164),
    21:(111,121,162,174),22:(116,138,174,191),23:(94,128,152,178),24:(89,111,147,164),
    25:(80,111,139,166),26:(107,117,165,171),27:(98,123,153,178),28:(107,126,170,183),
    29:(107,129,171,183),30:(109,128,169,183),31:(82,123,145,180),32:(107,123,170,181),
    33:(105,119,161,174),34:(90,117,151,174),35:(85,121,153,181),36:(80,129,146,183),
    37:(77,119,147,175),38:(110,111,175,168),39:(103,117,169,174),40:(103,119,173,172),
    41:(112,124,173,178),42:(123,124,180,176),43:(110,116,177,169),44:(108,116,174,170),
    45:(96,130,159,185),46:(113,111,175,164),47:(111,116,175,166),48:(115,123,164,162),
    49:(111,111,174,168),50:(114,119,174,174),51:(107,139,175,188),52:(102,113,168,168),
    53:(94,111,156,163),54:(113,109,172,162),
    62:(102,99,153,152),63:(109,121,170,174),64:(111,124,181,181),
    65:(109,138,177,192),66:(112,121,174,179),67:(107,121,171,183),68:(105,110,171,167),
    69:(94,108,163,169),70:(106,124,177,180),71:(96,124,171,184),72:(96,127,163,182),
    73:(103,135,167,176),74:(100,122,171,180),75:(85,118,186,158),76:(78,132,181,167),
    77:(73,132,198,176),78:(81,122,182,159),79:(78,115,190,157),80:(79,118,195,172),
    81:(69,113,177,175),82:(96,97,184,158),83:(78,92,188,164),84:(101,100,199,175),
    85:(69,93,194,178),86:(80,115,199,180),87:(72,99,180,184),88:(84,109,188,202),
    89:(50,96,166,198),96:(65,80,210,213),
    97:(65,76,202,201),98:(64,79,199,196),99:(63,74,198,194),100:(61,72,202,194),
    101:(61,69,201,201),102:(67,73,201,202),103:(68,73,198,195),104:(65,73,200,200),
    105:(63,77,188,191),106:(64,70,202,192),107:(68,69,195,198),108:(65,64,203,194),
    109:(53,66,207,206),110:(66,94,199,195),111:(63,84,203,187),112:(61,76,205,190),
    113:(59,67,203,205),114:(61,67,199,198),115:(61,73,204,196),116:(60,72,205,194),
    117:(57,79,199,186),118:(60,78,200,191),119:(63,74,203,185),120:(63,72,200,186),
    121:(64,78,199,189),122:(63,79,196,191),123:(62,78,204,193),124:(64,70,198,198),
    125:(61,74,198,193),126:(59,72,206,197),127:(62,80,203,198),128:(69,80,196,185),
    129:(62,77,200,186),130:(65,79,186,184),131:(67,75,198,195),132:(60,75,203,184),
    133:(58,80,209,186),134:(62,80,202,188),135:(58,74,203,194),136:(57,69,205,204),
    137:(57,89,199,181),138:(54,87,215,185),139:(62,74,201,173),140:(74,79,190,195),
    141:(63,63,207,203),142:(57,76,207,203),143:(61,63,207,203),144:(64,69,201,205),
    145:(56,70,198,210),146:(49,56,210,197),147:(61,87,205,186),148:(0,83,94,180),
    158:(40,204,211,256),159:(69,205,210,256),160:(26,218,211,256),
}

PARTIAL = {22,31,32,33,47,48,54,62,72,73,74,99,100,104,105,110,111,112,130,132,145,147,148,158,159,160}
BLURRED = set(range(75,90)) | {96,97,133,134,135,136,137,138,139,142,143}
OUTSIDE = {1,2,3} | set(range(90,96)) | set(range(149,158))
HIDDEN = set(range(4,13)) | set(range(55,62))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')

def main():
    if TARGET.exists():
        raise SystemExit(f'Refusing to overwrite {TARGET}')
    data=json.loads((SOURCE/'annotations.coco.json').read_text())
    anns={}
    for ann in data['annotations']:
        anns.setdefault(ann['image_id'],[]).append(ann)
    assert set(RECTS) | OUTSIDE | HIDDEN == set(range(1,161))
    assert not (set(RECTS) & (OUTSIDE | HIDDEN))
    TARGET.mkdir()
    (TARGET/'images').mkdir()
    shutil.copy2(SOURCE/'annotations.coco.json',TARGET/'annotations.coco.json')
    drafts={}
    for im in data['images']:
        i=im['id']
        os.link(SOURCE/'images'/im['file_name'], TARGET/'images'/im['file_name'])
        box=None
        if i in RECTS:
            x,y,w,h=anns[i][0]['bbox']
            side=max(36,int(max(w,h)*1.8))
            x0=max(0,min(im['width']-side,int(x+w/2-side/2)))
            y0=max(0,min(im['height']-side,int(y+h/2-side/2)))
            l,t,r,b=RECTS[i]
            x1,y1=x0+l*side/256,y0+t*side/256
            x2,y2=x0+r*side/256,y0+b*side/256
            # Small edge allowance includes antialiased/compressed boundary pixels.
            margin=1.0 if max(w,h)<40 else 2.0
            x1,y1=max(0,x1-margin),max(0,y1-margin)
            x2,y2=min(im['width'],x2+margin),min(im['height'],y2+margin)
            box=[round(x1,1),round(y1,1),round(x2-x1,1),round(y2-y1,1)]
            # Round against the image boundary without dropping edge pixels.
            box[2]=round(min(box[2],im['width']-box[0]),1)
            box[3]=round(min(box[3],im['height']-box[1]),1)
            state='visible_partial' if i in PARTIAL else 'visible_blurred' if i in BLURRED else 'visible_clear'
            reason='Visually inspected source and enlarged raw crop; box covers visible ball extent.'
            if i in BLURRED:
                reason+=' Includes motion/field-blending smear; these are not two separate match balls.'
            if i in {148,158,159,160}:
                reason+=' Ball is cut by the image edge; box ends at the image boundary.'
            if i==72:
                reason+=' Selected the active match ball beside the attacker, not the second source proposal.'
        elif i in OUTSIDE:
            state='out_of_frame'
            reason='Ball is outside this camera view, judged from the full image and adjacent frames.'
        else:
            state='occluded'
            reason=('Replay transition graphic covers the scene.' if i<13 else
                    'Defender occludes the ball. Do not box the striped shoulder/head as the ball; verify this difficult transition.')
        drafts[str(i)]={'visibility':state,'bbox':box,'source_annotation_id':None,'reason':reason}
    source_hash=digest(TARGET/'annotations.coco.json')
    write(TARGET/'review-drafts.json',{
        'schema_version':'1.0','annotation_task':'ball','source_annotations_sha256':source_hash,
        'author':'assistant-visual-inspection','human_approved':False,
        'method':'160 full-frame inspections plus enlarged raw crop inspections; manually specified rectangles',
        'drafts':drafts,
    })
    prior=json.loads((SOURCE/'review-state.json').read_text())
    shutil.copy2(SOURCE/'review-state.json',TARGET/'prior-review-state.snapshot.json')
    preserved={k:v for k,v in prior['reviews'].items() if v['visibility']!='visible_unspecified'}
    reset=[k for k in prior['reviews'] if k not in preserved]
    prior['reviews']=preserved
    prior['machine_drafts_sha256']=digest(TARGET/'review-drafts.json')
    prior['updated_at']=datetime.now(timezone.utc).isoformat()
    write(TARGET/'review-state.json',prior)
    session=BallAnnotationReviewStore(TARGET).session_payload()
    assert session['machine_drafts']['complete']
    assert all(x['machine_draft']['visibility']!='visible_unspecified' for x in session['items'])
    assert all(x['review'] is None or x['review']['visibility']!='visible_unspecified' for x in session['items'])
    for k,v in preserved.items():
        assert session['items'][int(k)-1]['review']['bbox']==v['bbox']
        assert session['items'][int(k)-1]['review']['visibility']==v['visibility']
    report={
        'source':str(SOURCE),'target':str(TARGET),'human_approved':False,'training_admitted':False,
        'visually_inspected_frames':160,'draft_counts':dict(Counter(v['visibility'] for v in drafts.values())),
        'preserved_saved_reviews':list(preserved),'generic_accepted_reviews_returned_to_draft':reset,
        'original_batch_unchanged':True,'progress':session['progress'],
        'note':'Keep research-only source license. Corrections remain drafts until user saves. Frames 55-61 especially warrant occlusion verification.',
    }
    write(TARGET/'visual-refinement-report.json',report)
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    main()
