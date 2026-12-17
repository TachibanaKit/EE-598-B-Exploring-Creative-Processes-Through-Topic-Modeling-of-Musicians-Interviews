#!/usr/bin/env python3
"""Conservative transcript cleaning. Python 3.9+, standard library only.
Input: Song Exploder raw XLSX (one episode per row). Output: four CSVs, including a manual bracket review queue.
V5: 31 source-verified, episode-specific annotation corrections.
No segmentation, lowercasing, lemmatization or stopword removal.
"""
import argparse
import csv
import hashlib
import re
import unicodedata
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter

NS = {'x': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
HRISHI = {'hrishikesh', 'hrishikesh hirway', 'hirway', 'hrishi', 'hh'}
THAO = {'thao', 'thao nguyen'}
UNKNOWN = '[unidentified]'
SPEAKER = re.compile(r"^([^\W\d_][\w .’'&\-]{0,48}):\s*(.*)$", re.UNICODE)
NOT_NAMES = {'music','vocals','vocal','guitar','drums','bass','piano','synth','audio','sound','lyrics','lyric','song','episode','credits','voice memo','chorus','verse','sample','beat','instrumental','intro','outro','demo','note','notes','example'}
LOWER_NAMES = {'twigs'}
COPYRIGHT = re.compile(r'^\s*(?:©|\(c\)|copyright)\s*\d{4}\b.*$',re.I)
OPEN = re.compile(r"\b(?:you(?:['’]re| are) listening to song exploder|my name(?:['’]s| is) hrishikesh hirway|i['’]m hrishikesh hirway|this episode contains explicit language)\b",re.I)
THAO_OPEN = re.compile(r"you(?:['’]re| are) listening to song exploder|my name(?:['’]s| is) thao nguyen",re.I)
OUTRO = re.compile(r"^(?:(?:and |so )?now,?\s+(?:here(?:['’]s| is)|you(?:['’]ll| will) hear).{0,260}\b(?:in its entirety|in full|full (?:recording|song|version))|(?:and )?here(?:['’]s| is) the full (?:recording|song|version)|visit songexploder\.(?:net|com)|(?:thank you|thanks) for listening|song exploder is (?:made|produced|a proud member)|this episode (?:was|is) (?:produced|edited|mixed))",re.I)
AD = re.compile(r"^(?:this (?:episode|show|podcast) (?:is|was) (?:sponsored|supported|brought to you)|(?:a |our )?sponsor(?:s)? (?:of|for) (?:this|the) (?:episode|show)|(?:we(?:['’]ll| will) be back|more (?:with|after)|(?:my|our) conversation .{0,80} continues) .{0,100}(?:after (?:this|the) break|after (?:a |these )?(?:message|word)s?))",re.I)
PROMO = re.compile(r"^(?:you can (?:subscribe|find (?:the show|song exploder|all the past episodes))|(?:if you(?:['’]d| would) like to hear more from me,? )?(?:you can )?subscribe to (?:my newsletter|song exploder|the podcast)|(?:visit|go to) songexploder\.(?:net|com)|(?:you can )?learn more at radiotopia\.fm)",re.I)
QUESTION = re.compile(r"\?|\b(?:i asked (?:him|her|them|[A-Z][\w’'-]+)|i (?:was wondering|wanted to ask)|tell me (?:about|how|why)|can you (?:tell|explain|describe|talk))\b",re.I)
CUE_TERMS = r"(?:vocals?|music|drums?|guitars?|piano|bass|synth(?:esizer)?s?|instrumentals?|strings|beats?|audio|sound|voice memo|vocal loop|samples?|chorus|verse|laughter|laughs?|chuckles?|applause|keyboard|percussion|organ|saxophone|horns?|claps?|harp|orchestra|violin|brass|choir|cello|808|drum machine|pedal steel|demo|main title theme|ad break|sings)"
CUE_WORD = re.compile(r'\b'+CUE_TERMS+r'\b',re.I)
# Restrict inline removal to recognizably stage-direction-like descriptions.
CUE_SIMPLE = re.compile(r"^(?:[\w’'-]+\s+){0,5}"+CUE_TERMS+r"(?:\s+(?:end[s]?|fade[sd]?|fading|out|in|join[s]?|play[s]?|playing|solo|sound[s]?|loop|intro|outro|with|and|continue[s]?|enter[s]?|recording|demo|track|starts?|stops?|along)\b[\w\s’'/-]*)?$",re.I)
QUOTED_PLAYBACK = re.compile(r'^[“"‘].+?[”"’]\s*(?:[-–—]?\s*by\b.*|(?:intro|outro|demo|instrumental|fades?|ends?|plays?|beat|vocals?|chorus|verse)\b.*)$',re.I|re.S)
EXTRA_CUE = re.compile(r"^(?:(?:synth|vocal|bass) pad|ad[ -]?libs?|trumpet|drone|pianos?|wurlitzer|piano (?:riff|stem|chords)|drum fill|violins?|shaker|banjo|ukulele|xylophone|harpsichord|field recording|cs-80|mellotron|celeste|fula flute|processed fula flute|dictaphone recording|steel guitar|electric sitar|glockenspiel|pause|ebow|dewanatron|hocketing|juno|rumble|metronome|breathing|cuíca|(?:blue|white) noise|lyrics end|guitar chords|keyboard chords|bass drone|guitar, bass, and drums|strings, bass, and drums)(?: (?:ends?|fades?|plays?))?$", re.I)
# V3: explicit non-verbal actions and audio demonstrations. Do not remove arbitrary bracketed prose.
NONVERBAL = re.compile(r"(?:laugh(?:ter|er|s|ing)?|chuckl(?:e|es|ing)|mouth sounds?|vocaliz(?:e|es|ing|ation)|sung|singing|wordless singing|sighs?|gasps?|grunts?|humming|hums?|breath(?:ing)?|inhales?|exhales?|inaudible(?: mumbling)?|snaps fingers|clears throat|coughs?|sneezes?)", re.I)
BRACKET_ACTION = re.compile(r"^(?:sings|hums|mimics|imitates|vocalizes|snaps fingers)(?:\s+[^\[\]\n]{1,180})?$", re.I)
AUDIO_LIST = re.compile(r"^(?:(?:glockenspiel|violin|synth(?:esizer)?|drums?|bass|guitar|piano|strings|keyboard|organ|vocals?|percussion|cello|brass|horns?|cymbals|mandolin|harmonica|accordion)(?:s)?(?:,\s*|\s+and\s+|\s*,\s*and\s+))*?(?:glockenspiel|violin|synth(?:esizer)?|drums?|bass|guitar|piano|strings|keyboard|organ|vocals?|percussion|cello|brass|horns?|cymbals|mandolin|harmonica|accordion)(?:s)?\s+(?:fade[s]?|fading|end[s]?|play[s]?|join[s]?|stop[s]?)$",re.I)

def extra_nonverbal(inner, opener):
    return bool(NONVERBAL.fullmatch(inner) or AUDIO_LIST.fullmatch(inner) or (opener == '[' and BRACKET_ACTION.fullmatch(inner)))

SHOW_LINK = re.compile(r"\b(?:songexploder\.(?:net|com)|radiotopia\.fm|@songexploder|song exploder website)\b", re.I)
SHOW_PROMO = re.compile(r"(?:\bnext time on song exploder\b|\bin the next episode\b|\b(?:thanks|thank you) for listening\b|\b(?:past and future|all the past|all the other) episodes\b|\bsong exploder (?:was created|is a proud member)\b|\b(?:this episode was produced|the episode artwork is by)\b|\b(?:find|follow) (?:the|this) show on (?:twitter|instagram|facebook)\b|\b(?:subscribe to|sign up for) my newsletter\b|\bsong exploder (?:t-shirt|shirt)\b)", re.I)
FULL_SONG = re.compile(r"(?:and now,?\s+here(?:['’]s| is)|coming up,?\s+you(?:['’]ll| will) hear)", re.I)
# High precision anchors for a final show outro, including mislabeled speech.
NEXT_SHOW = re.compile(r"^(?:so,?\s+)?(?:coming up\s+)?next time on song exploder\b", re.I)
GUEST_TOUR = re.compile(r"^(?:and now|now) (?:we(?:['’]re| are) at the .{1,45}anniversary|we(?:['’]re| are) going on tour).{0,220}\b(?:going on tour|deluxe reissue|tickets)\b", re.I)
WORDS = re.compile(r"\b\w+(?:[’'\-]\w+)*\b",re.UNICODE)
ABBR = re.compile(r'\b(?:Mr|Mrs|Ms|Dr|Prof|St|Jr|Sr|vs|etc|e\.g|i\.e|U\.S|U\.K|a\.m|p\.m)\.',re.I)

def wc(s): return len(WORDS.findall(s))
def flat(s): return re.sub(r'\s+',' ',s).strip()
def normalize(s):
    return ''.join(c for c in unicodedata.normalize('NFC',s) if unicodedata.category(c)!='Cf').replace('\r\n','\n').replace('\r','\n')

def load_raw(path):
    with zipfile.ZipFile(path) as z:
        shared=[]
        if 'xl/sharedStrings.xml' in z.namelist():
            root=ET.fromstring(z.read('xl/sharedStrings.xml'))
            shared=[''.join(t.text or '' for t in e.findall('.//x:t',NS)) for e in root.findall('x:si',NS)]
        root=ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
        header=None
        for row in root.findall('.//x:sheetData/x:row',NS):
            cells={}
            for c in row.findall('x:c',NS):
                key=re.match('[A-Z]+',c.get('r')).group()
                v=c.findtext('x:v',default='',namespaces=NS) or ''
                if c.get('t')=='inlineStr': v=''.join(t.text or '' for t in c.findall('.//x:t',NS))
                elif c.get('t')=='s': v=shared[int(v)]
                cells[key]=v
            if header is None:
                header=cells
                if 'raw_text_part_1' not in header.values(): raise ValueError('Expected raw_text_part_1 in input XLSX.')
                continue
            d={h:cells.get(k,'') for k,h in header.items() if h}
            cols=sorted((k for k in d if re.fullmatch(r'raw_text_part_\d+',k)),key=lambda k:int(k.rsplit('_',1)[1]))
            d['raw']=''.join(d[k] for k in cols)
            d['source_row']=row.get('r','')
            if d.get('episode_number') or d['raw']: yield d

def split_sentences(s):
    marker='\ue000'
    s=ABBR.sub(lambda m:m.group().replace('.',marker),s)
    s=re.sub(r'(?<=\d)\.(?=\d)',marker,s)
    return [p.replace(marker,'.') for p in re.split(r'(?<=[.!?])\s+|(?<=[.!?][”"] )',s) if p.strip()]

def label(line):
    m=SPEAKER.match(line.strip())
    if not m: return None
    n=m[1].strip(); k=n.casefold()
    if k in NOT_NAMES or len(n.split())>5: return None
    if k in HRISHI|THAO|LOWER_NAMES|{'host','interviewer'} or all(w[0].isupper() or w in {'de','van','von','&','of','the'} for w in n.split()): return n,m[2]
    return None

# Bracket conventions: all balanced () / [] are annotations by default.
# Never match across a speaker turn or blank paragraph boundary. A long or
# ambiguous span is retained for review rather than risking deletion of speech.
REVIEW_FIELDS = ['episode_number','artist','song','source_row','line_number',
                 'issue','speaker','fragment','context_before','context_after',
                 'suggested_action','manual_action']
LIST_CLOSE = re.compile(r'(?<!\w)(?:[A-Za-z]|\d{1,2}|[ivxlcdm]{1,5})$', re.I)
MISTYPED_CUE = re.compile(r'^\s*\*\s*(?:camera click|click|laughs?|laughter|sighs?|applause|music fades?)\s*\)\s*$',re.I)
CUE_START = re.compile(r'^\s*(?:[\w’\'-]+\s+){0,6}(?:vocals?|lyrics?|samples?|music|drums?|guitars?|piano|synth(?:esizer)?s?|voice memo)\s*:',re.I)

def clean_brackets(text, remove, flags, review, d):
    # Normalize fullwidth brackets, without normalizing the rest of the speech.
    text = text.translate(str.maketrans('（）［］','()[]'))
    lines = text.splitlines(keepends=True)
    blocks=[]; start=0; offset=0; speaker=''; speakers={}; starts=[]
    for n,line in enumerate(lines):
        starts.append(offset)
        lab=label(line)
        if lab or not line.strip():
            if offset>start: blocks.append((start,offset,speaker))
            start=offset
            if lab: speaker=lab[0]
        offset+=len(line)
        if not line.strip():
            if offset>start: blocks.append((start,offset,speaker))
            start=offset
    if start<len(text): blocks.append((start,len(text),speaker))
    import bisect
    deletions=[]
    def record(a,b,why,who):
        deletions.append((a,b))
        remove(why,text[a:b],who)
    def queue(a,b,issue,who):
        flags.append('unbalanced_annotation_review')
        review.append({'episode_number':d.get('episode_number',''), 'artist':d.get('artist',''),
          'song':d.get('song',''),'source_row':d.get('source_row',''),
          'line_number':bisect.bisect_right(starts,a),'issue':issue,'speaker':who,
          'fragment':text[a:b], 'context_before':text[max(0,a-240):a],
          'context_after':text[b:b+240],'suggested_action':'Inspect raw passage; retain speech; remove annotation only if boundary is clear.', 'manual_action':''})
    for a,b,who in blocks:
        block=text[a:b]
        if MISTYPED_CUE.fullmatch(block):
            record(a,a+len(block.rstrip('\r\n')),'malformed_audio_annotation',who); continue
        stack=[]; pairs=[]; stray=[]; mismatches=[]
        for i in range(a,b):
            c=text[i]
            if c in '([': stack.append((c,i))
            elif c in ')]':
                if stack and (stack[-1][0],c) in {('(',')'),('[',']')}:
                    _,j=stack.pop(); pairs.append((j,i+1))
                elif stack:
                    mismatches.append(i)
                    # A mismatched closer must not bridge otherwise unrelated spans.
                    # Keep the openers for review and restart the stack.
                    for _,j in stack: queue(j,min(b,j+240),'mismatched_bracket',who)
                    stack.clear()
                    queue(i,i+1,'mismatched_closer',who)
                else: stray.append(i)
        # Keep only outermost complete spans; nested pairs are audited once.
        outer=[]
        for j,k in sorted(pairs,key=lambda p:(p[0],-p[1])):
            if outer and j<outer[-1][1]: continue
            outer.append((j,k))
        for j,k in outer:
            if k-j>2200 or wc(text[j:k])>350:
                queue(j,k,'unusually_long_balanced_span',who)
            else:
                record(j,k,'balanced_bracket_annotation',who)
        # A single unmatched opener can be repaired only when the whole
        # original line is an explicit audio/lyric cue (not spoken prose).
        for _,j in stack:
            line_start=text.rfind('\n',a,j)+1 if '\n' in text[a:j] else a
            line_end=text.find('\n',j,b)
            if line_end<0: line_end=b
            tail=text[j+1:line_end].strip()
            if (len(stack)==1 and not text[line_start:j].strip()
                and not text[line_end:b].strip()
                and CUE_START.match(tail) and wc(tail)<=100
                and not any(j<k<line_end for k,_ in outer)):
                record(j,line_end,'unclosed_explicit_audio_annotation',who)
            else:
                queue(j,min(b,max(j+1,line_end)),'unclosed_opener',who)
        for i in stray:
            # Preserve enumerations such as A), B), 1), ii).
            prefix=text[max(a,i-12):i]
            if text[i]==')' and LIST_CLOSE.search(prefix): continue
            # Extra ')' in '(Guitar))', or other standalone surplus closer:
            # removing just the punctuation never deletes speech.
            record(i,i+1,'unmatched_closing_symbol',who)
    # Apply non-overlapping deletion ranges without erasing paragraph boundaries.
    out=[]; prev=0
    for a,b in sorted(deletions):
        if a<prev: continue
        out.append(text[prev:a]); out.append(' '); prev=b
    out.append(text[prev:])
    return ''.join(out)

# Individually reviewed spans from the supplied 316-episode source workbook.
# Exact text guards prevent deleting a different passage if the input changes.
MANUAL_PATCHES = {'95': [(1,
         34,
         42,
         '(Moonlight audio clip:\n'
         'Juan: “I was a wild little shorty, man. Just like you. Running around with no shoes on, when the\n'
         'moon was out. This one time, I ran by this old, this old lady. I was runnin’ and hollerin’, and\n'
         'cuttin’ a fool, boy. This old lady, she stopped me. She said, ‘Runnin’ around, catching up all\n'
         'that light. In Moonlight, black boys look blue. You blue, that’s what I’m gon’ call you. ‘“Blue”’.”\n'
         'Little: “So your name ‘Blue’?”\n'
         '\n'
         'Juan: [Chuckles] “Nah.” [Pause] “At some point you gotta decide for yourself who you gonna\n'
         'be.”)',
         'recorded_audio_excerpt')],
 '109': [(2, 422, 422, '(Vocals join: “When the foam doesn’t sing”', 'malformed_audio_annotation')],
 '125': [(3,
          201,
          201,
          '(Vocals: “I need something to breathe (Something to breathe)”',
          'malformed_audio_annotation')],
 '163': [(4,
          250,
          253,
          '(“A Letter to My Nephew” by JAMES BALDWIN: “These men are your brothers, your lost\n'
          'younger brothers. And if the word “integration” means anything, this is what it means, that we\n'
          'with love shall force our brothers to see themselves as they are, to cease fleeing from reality\n'
          'and begin to change it, for this is your home, my friend. Do not be driven from it.”',
          'recorded_audio_excerpt'),
         (5, 255, 255, '((Synth pad ends)', 'malformed_audio_annotation')],
 '227': [(6,
          193,
          194,
          '(Vocals with piano: “Me out in my garden and you out on your walk / Is all the distance this poor\n'
          'girl can take”',
          'malformed_audio_annotation')],
 '229': [(7,
          38,
          38,
          '(“I had to, like, open the bruise up, and let some of the bruise blood come out to show them”',
          'malformed_audio_annotation')],
 '233': [(8,
          261,
          262,
          '(Vocals: “Never going to make you cry (Make you cry) / Never gonna say goodbye (Say\n'
          'goodbye) / Never gonna tell a lie and hurt you (Hurt you”)',
          'malformed_audio_annotation')],
 '234': [(9,
          34,
          35,
          '(Voice memo with piano: “Haven’t looked up in a while / But I can sure as hell fake a smile /\n'
          '(Mumbles”)',
          'malformed_audio_annotation'),
         (10,
          96,
          97,
          '(Vocals and beat: “I’m on a humble quest / And damn I do my best / Not gonna hold my breath\n'
          '‘cause I still haven’t found it yet”',
          'malformed_audio_annotation')],
 '235': [(11,
          46,
          52,
          '(Jacob:          “I love something about the, ‘between the dreams in the dumpsters’.\n'
          '\n'
          '(Synth plays)\n'
          '\n'
          'Monica:     ‘We were talking out back by the garbage cans’\n'
          '\n'
          'Jacob:     Oh yeah!”)',
          'recorded_audio_excerpt'),
         (12,
          57,
          60,
          '(Jacob:       Wait, I’m sorry. Top of that section?\n'
          '\n'
          'Monica:     ‘We were talking out back by the garbage cans / About dreams that we had and\n'
          '              the five-year plan / Missing the mark, I’m laughing in the dark’)',
          'recorded_audio_excerpt'),
         (13,
          123,
          124,
          '(Vocals: “Convince myself that I’m without a god / A spiritual fraud who got lost in her own sad\n'
          'song”',
          'malformed_audio_annotation'),
         (14,
          146,
          147,
          '(Vocals: “We were talking out back by the garbage cans / About dreams that we had, and the\n'
          'five-year plan”',
          'malformed_audio_annotation'),
         (15,
          211,
          212,
          '(Vocals: “Pledge allegiance to some sanity / It comes into view for a moment or two, then it\n'
          'leaves me”',
          'malformed_audio_annotation'),
         (16,
          244,
          245,
          '(Vocals: “I was talking out back with an empty man / He said, ‘member times that we had\n'
          'before you go in that van”',
          'malformed_audio_annotation')],
 '237': [(17,
          107,
          109,
          '(Vocals: “I don’t want no struggles / I don’t want no fears / I don’t want no struggles / I don’t\n'
          'want no fears / I don’t want no struggles / I don’t want no / Does it make sense to you / Why\n'
          'I cut it off?”',
          'malformed_audio_annotation'),
         (18,
          165,
          166,
          '(Vocals join: “It’s been so long since I had a sew in / With a frontal and some color /  If I cut\n'
          "it all off, will it even grow? / It'll grow back real long / Gotta prove them all wrong”",
          'malformed_audio_annotation'),
         (19,
          178,
          180,
          '(Vocals: “Hope he still loves me if he knows that this weave is getting old / The extension\n'
          'that I had to offer / He said, "Baby, don\'t you bother / But when it\'s gone just don\'t act\n'
          'surprised"',
          'malformed_audio_annotation')],
 '239': [(20,
          264,
          265,
          '(Clean, Pitched and Vocoder vocals: “Don’t cry for me / ‘Cause I’ll find my way / You’ll wake up\n'
          'one day / (But it’ll be too late”)',
          'malformed_audio_annotation')],
 '245': [(21,
          344,
          353,
          '( [dialogue from movie with background music]:\n'
          '\n'
          '“If nothing matters, then all the pain and guilt you feel from making nothing of your life… goes\n'
          'away…”\n'
          '\n'
          ' [music swells, then abruptly stops]\n'
          '\n'
          ' [Stephanie sings] “Sucked… into… a bagel… )\n'
          '\n'
          ' [music returns])',
          'recorded_audio_excerpt')],
 '249': [(22,
          36,
          40,
          '(Archival tape: “And we’ll be back here with more music for ya, at The Perch, 103.6”\n'
          '\n'
          '“6FM!”\n'
          '\n'
          '“All riiiiiiight. Here we go.”)',
          'recorded_audio_excerpt'),
         (23,
          50,
          54,
          '(Archival tape: Hi, I’m Ken Blume, happy to be here. We’re playing one tape with me and my\n'
          'keyboard, and my dad’s helping me out. Um, have a happy turkey day.”\n'
          '\n'
          ' “You don’t have to put your lips on it, just right about there works, see? You want that coming in\n'
          'right about there. We are 103.6FM.”)',
          'recorded_audio_excerpt')],
 '251': [(24,
          211,
          213,
          '(Voice memo: “참지않고 다보여준다 상상해봤었지 / 그런데 나는 / 울지않고 어깨피고 걷자 말했었었지 /\n'
          '그런데 나는 / I like flipping the pages  / And feeling the physical weight of how much time has /\n'
          'Passed me by, passed me by, passed me by, passed me by”',
          'malformed_audio_annotation')],
 '256': [(25,
          173,
          176,
          '(Vocals: (“I remember, I remember I was all alone / Late night, you would call my phone / Just to\n'
          "check if I was blessed 'cause you knew I was low / Head gone rolling off the throne / I\n"
          'remember, I remember we was in the park / Late night, made love on the grass / Got my head in\n'
          'the clouds, counting all my stars / In my ears, said the world was ours”)',
          'malformed_audio_annotation')],
 '257': [(26, 217, 217, '(“Dark Days” by LOCAL NATIVES - lead vocals', 'malformed_audio_annotation')],
 '266': [(27,
          340,
          340,
          '("The District Sleeps Alone Tonight" by THE POSTAL SERVICE - outtakes of Jenny vocals',
          'malformed_audio_annotation')],
 '272': [(28,
          93,
          93,
          '‘(Vocals: “We’re floating out in space / Space / Do you realize’*',
          'malformed_audio_annotation')],
 '303': [(29,
          307,
          309,
          '(Werner Herzog clip: “Of course, there’s a lot of misery… But it is the same misery that is all\n'
          'around us. The trees here are in misery, and the birds are in misery. I don’t think they, they sing;\n'
          'they just screech in pain.”',
          'recorded_audio_excerpt')],
 '315': [(30,
          146,
          147,
          '(piano & vocals: “I love you more than I ever did before, the feeling grows and grows / Let’s\n'
          'carry on making ripples in a pond, and we’ll see how far it goes”',
          'malformed_audio_annotation')],
 '318': [(31,
          106,
          107,
          '(voice memo - Suki singing: “We’re back in love again.” / Jules: “Yeah. That’s right (chuckles)” /\n'
          'Suki: “Ooh-oh”)',
          'recorded_audio_excerpt')]}
RESOLVED_FIELDS = ['review_id','episode_number','artist','song','line_start','line_end','decision','reason','original_passage','proposed_cleaned_passage','removed_text']

def apply_reviewed_patches(text, d, remove, flags, review, resolved):
    # Locate ALL spans in the original string before making any changes.
    lines=text.split('\n')
    intervals=[]
    for rid,start,end,expected,reason in MANUAL_PATCHES.get(d.get('episode_number',''), []):
        actual='\n'.join(lines[start-1:end])
        if actual!=expected:
            # Never guess a deletion boundary on a changed source.
            flags.append('manual_patch_source_mismatch')
            review.append({'episode_number':d.get('episode_number',''),'artist':d.get('artist',''),'song':d.get('song',''),'source_row':d.get('source_row',''),'line_number':start,'issue':'manual_patch_source_mismatch','speaker':'','fragment':actual,'context_before':'','context_after':'','suggested_action':'Source changed: inspect the original workbook. No manual patch was applied.','manual_action':''})
            continue
        intervals.append((start,end,rid,expected,reason))
    deleted={j for start,end,*_ in intervals for j in range(start-1,end)}
    # Include the same surrounding lines in both columns; only the reviewed
    # target span is omitted in the proposed version. Other cleaning rules
    # are deliberately not applied to this comparison.
    for start,end,rid,expected,reason in intervals:
        left=max(0,start-7); right=min(len(lines),end+6)
        # Show nearby substantive context on either side of the annotation.
        original='\n'.join(lines[left:right])
        proposed='\n'.join(lines[left:start-1]+lines[end:right])
        resolved.append({'review_id':rid,'episode_number':d.get('episode_number',''),'artist':d.get('artist',''),'song':d.get('song',''),'line_start':start,'line_end':end,'decision':'REMOVE','reason':reason,'original_passage':original,'proposed_cleaned_passage':proposed,'removed_text':expected})
        remove('manual_review_'+reason,expected)
    # Preserve original line positions for any remaining bracket review.
    return '\n'.join('' if j in deleted else l for j,l in enumerate(lines))

def clean_episode(d):
    raw=d['raw']; text=normalize(raw); audit=[]; flags=[]; review=[]; resolved=[]
    def remove(reason,content,who='',turn=''):
        if content.strip(): audit.append({'episode_number':d.get('episode_number',''),'source_row':d['source_row'],'speaker':who,'turn_index':turn,'reason':reason,'removed_text':content,'removed_word_count':wc(content)})
    # Remove only a confirmed 3-line cover header; never discard an arbitrary prefix.
    lines=text.splitlines(); nonempty=[i for i,l in enumerate(lines) if l.strip()]
    head=nonempty[:3]
    if len(head)==3 and any(re.fullmatch(r'Song Exploder',lines[i].strip(),re.I) for i in head) and any(re.fullmatch(r'Episode\s+\d+\s*',lines[i].strip(),re.I) for i in head):
        title=[lines[i].strip() for i in head if not re.fullmatch(r'Song Exploder|Episode\s+\d+',lines[i].strip(),re.I)][0]
        if not d.get('artist') or not d.get('song'):
            parts=re.split(r'\s+[-–—]\s+',title,maxsplit=1)
            if len(parts)==2:
                d['artist']=d.get('artist') or parts[0]; d['song']=d.get('song') or parts[1]
        remove('pdf_header','\n'.join(lines[:head[-1]+1])); lines=lines[head[-1]+1:]
    else: flags.append('header_not_matched')
    kept=[]
    for l in lines:
        if COPYRIGHT.fullmatch(l): remove('copyright',l)
        elif re.fullmatch(r'\s*(?:Song Exploder|Episode\s+\d+)\s*',l,re.I): remove('repeated_header',l)
        else: kept.append(l)
    text='\n'.join(kept)
    # V4: remove bracket annotations before merging PDF lines.
    text = apply_reviewed_patches(text, d, remove, flags, review, resolved)
    text = clean_brackets(text, remove, flags, review, d)
    # Read speaker turns without using paragraph length as a segmentation boundary.
    turns=[]; who=UNKNOWN; buf=[]
    def flush():
        t=flat(' '.join(buf))
        if t: turns.append((who,t))
    for l in text.splitlines():
        m=label(l)
        if m:
            flush(); who=m[0]; buf=[m[1]]
        else:
            if l.strip(): buf.append(l.strip())
    flush()
    hosts=set(); episode=d.get('episode_number','')
    # Hrishikesh is a host in this corpus. Thao can be host OR artist.
    for who,t in turns:
        k=who.casefold()
        if k in HRISHI|{'host','interviewer'}: hosts.add(k)
        if k in THAO and episode!='69' and (THAO_OPEN.search(t) or episode in {'141','151','152','153','154','155','156','157','158','159','161','162','163','165','166','168','170','171','172','173','174'}): hosts.add(k)
    if episode=='69': hosts-=THAO
    if not hosts: flags.append('host_not_identified')
    guests=[i for i,(w,t) in enumerate(turns) if w!=UNKNOWN and w.casefold() not in hosts]
    first=min(guests,default=len(turns)); last=max(guests,default=-1)
    if not guests: flags.append('no_identified_guest')
    # Final-pass outro handling. Only near the end; protect genuine questions.
    # A terminal "Next time on Song Exploder" announces the next episode, even
    # when its continuation is erroneously labeled as a guest in the PDF.
    # For a mixed guest turn, remove only an explicit full-song transition
    # followed by recognizable show promotion; preserve the preceding answer.
    cutoff=None
    for i in range(max(0,len(turns)-5),len(turns)):
        who,t=turns[i]; ishost=who.casefold() in hosts
        if ishost and re.search(r'\bnext time on song exploder\b',t,re.I) and not QUESTION.search(t):
            suffix=' '.join(x for _,x in turns[i:])
            if i==len(turns)-1 or (len(turns)-i==2 and (SHOW_LINK.search(turns[i+1][1]) or SHOW_PROMO.search(turns[i+1][1]) or (turns[i+1][0]!=UNKNOWN and turns[i+1][0].casefold() not in hosts and not any(w.casefold()==turns[i+1][0].casefold() for w,_ in turns[:i])))):
                cutoff=i; break
    if cutoff is not None:
        for j,(who,t) in enumerate(turns[cutoff:],cutoff+1): remove('final_next_episode_outro',t,who,j)
        turns=turns[:cutoff]
    # Recompute guest bounds after terminal boilerplate removal.
    guests=[i for i,(w,t) in enumerate(turns) if w!=UNKNOWN and w.casefold() not in hosts]
    first=min(guests,default=len(turns)); last=max(guests,default=-1)
    cleaned=[]; guest_words=0; host_words=0; unknown_words=0
    for i,(who,t) in enumerate(turns):
        ishost=who.casefold() in hosts
        if not ishost and i==len(turns)-1 and i>0 and turns[i-1][0].casefold() in hosts and SHOW_LINK.search(turns[i-1][1]) and re.search(r'\bthis episode was produced\b',t,re.I) and SHOW_LINK.search(t):
            prefix=re.split(r'\bthis episode was produced\b',t,maxsplit=1,flags=re.I)[0]
            if wc(prefix)<=15:
                remove('final_mislabeled_credits',t,who,i+1); continue
        # Only trim a mislabeled final guest turn at an unmistakable show transition.
        if not ishost and i>=len(turns)-3:
            for m in FULL_SONG.finditer(t):
                tail=t[m.start():]
                if (re.search(r'\bin (?:its entirety|full)\b|\bfull song\b',tail,re.I) and (SHOW_LINK.search(tail) or SHOW_PROMO.search(tail))):
                    remove('final_mislabeled_show_outro',tail,who,i+1); t=t[:m.start()].rstrip(' —-'); break
        # Explicit final host promotion, including multi-sentence credits.
        if ishost and (i>last or (i>=len(turns)-8 and (SHOW_LINK.search(t) or re.search(r'\bnext time on song exploder\b',t,re.I)) and SHOW_PROMO.search(t))) and (SHOW_LINK.search(t) or SHOW_PROMO.search(t)):
            # Final host turns can contain a question: retain that question rather than discard it.
            if not QUESTION.search(t):
                remove('final_host_outro',t,who,i+1); continue
        if ishost and guests:
            # Opening narration before first recognized guest: keep genuine question or reported prompt in full.
            if i<first and not QUESTION.search(t):
                remove('host_introduction',t,who,i+1); continue
            # Entire final host turn only when it begins with an explicit end-of-show marker.
            if i>last and OUTRO.search(t) and not QUESTION.search(t):
                remove('host_outro',t,who,i+1); continue
            if not QUESTION.search(t) and (AD.search(t) or PROMO.search(t)):
                # Remove only if the turn is exclusively recognizable promotional material; mixed turns go sentence by sentence.
                parts=split_sentences(t)
                if len(parts)==1:
                    remove('advertisement_or_promotion',t,who,i+1); continue
            parts=[]
            for p in split_sentences(t):
                p=p.strip()
                if not QUESTION.search(p) and (AD.search(p) or PROMO.search(p) or OUTRO.search(p) or OPEN.search(p) or (i>last and (SHOW_LINK.search(p) or SHOW_PROMO.search(p)))):
                    remove('host_boilerplate_or_promotion',p,who,i+1)
                else: parts.append(p)
            t=' '.join(parts)
        # A standalone, explicit future tour/reissue announcement in a final
        # guest sentence is removable; retain preceding release history.
        if not ishost and i==last:
            parts=split_sentences(t)
            if parts and GUEST_TOUR.search(parts[-1]):
                remove('final_guest_tour_announcement',parts[-1],who,i+1); t=' '.join(parts[:-1])
        # Guest content is NOT removed based on self-introduction, personal history, or guessed topic.
        # Uncertain promotion is flagged rather than silently dropped.
        if not ishost and re.search(r'\b(?:going on tour this (?:summer|fall|year)|tickets (?:are|go) on sale|deluxe reissue)\b',t,re.I): flags.append('possible_guest_promotion')
        if not t.strip(): continue
        if who==UNKNOWN: unknown_words+=wc(t); flags.append('unidentified_speech')
        elif ishost: host_words+=wc(t)
        else: guest_words+=wc(t)
        cleaned.append((who,t))
    # Preserve speaker labels so the next script can perform Q&A structural grouping.
    final='\n\n'.join((w+': ' if w!=UNKNOWN else '')+t for w,t in cleaned)
    before=wc(raw); after=wc(final)
    if not final: flags.append('empty_cleaned_text')
    if not guest_words: flags.append('no_guest_words')
    if before and after/before<.5: flags.append('high_removal_ratio')
    if after<100: flags.append('short_document')
    meta={k:d.get(k,'') for k in ['episode_number','artist','song','source_pdf','source_row','extraction_status']}
    record={**meta,'host_speakers':'; '.join(sorted({w for w,t in turns if w.casefold() in hosts})),'guest_speakers':'; '.join(dict.fromkeys(w for w,t in cleaned if w!=UNKNOWN and w.casefold() not in hosts)),'cleaned_text':final}
    summary={**meta,'host_speakers':record['host_speakers'],'guest_speakers':record['guest_speakers'],'raw_word_count':before,'cleaned_word_count':after,'guest_word_count':guest_words,'host_word_count':host_words,'unidentified_word_count':unknown_words,'net_word_reduction_pct':round(100*(before-after)/before,2) if before else 0,'removed_passages':len(audit),'review_flags':'; '.join(sorted(set(flags)))}
    return record,summary,audit,review,resolved

def write_csv(path, rows, fields):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=None)
    p.add_argument('--output-dir',type=Path,default=None)
    p.add_argument('--episodes',nargs='+',type=int,default=None)
    a=p.parse_args(); here=Path(__file__).resolve().parent
    if a.input is None:
        candidates=[here/'song_exploder_raw(1).xlsx',here/'song_exploder_raw.xlsx']
        a.input=next((x for x in candidates if x.exists()),candidates[0])
    if not a.input.exists(): p.error('Input not found. Use --input "path/to/song_exploder_raw.xlsx"')
    dest=a.output_dir or a.input.resolve().parent/'cleaning_results_v5'; dest.mkdir(parents=True,exist_ok=True)
    records=[]; summaries=[]; audit=[]; reviews=[]; resolved_all=[]; seen={}
    for d in load_raw(a.input):
        if a.episodes and d.get('episode_number') not in {str(n) for n in a.episodes}: continue
        rec,s,removed,review,resolved=clean_episode(d)
        resolved_all.extend(resolved)
        reviews.extend(review)
        key=hashlib.sha256(flat(d['raw']).encode('utf-8')).hexdigest()
        if key in seen: s['review_flags']='; '.join(filter(None,[s['review_flags'],'duplicate_raw_of_'+seen[key]]))
        else: seen[key]=d.get('episode_number','')
        records.append(rec); summaries.append(s); audit.extend(removed)
    if not records: p.error('No matching episodes found.')
    write_csv(dest/'cleaned_interviews.csv',records,list(records[0]))
    write_csv(dest/'cleaning_summary.csv',summaries,list(summaries[0]))
    write_csv(dest/'removed_content.csv',audit,['episode_number','source_row','speaker','turn_index','reason','removed_text','removed_word_count'])
    write_csv(dest/'manual_review.csv',reviews,REVIEW_FIELDS)
    write_csv(dest/'manual_review_resolved.csv', sorted(resolved_all,key=lambda r:r['review_id']), RESOLVED_FIELDS)
    print('Applied manual corrections:',len(resolved_all))
    print('Unresolved bracket cases:',len(reviews))
    print('Episodes:',len(records)); print('Removal counts:',dict(Counter(r['reason'] for r in audit)))
    print('Episodes flagged for review:',sum(bool(r['review_flags']) for r in summaries))
    print('Results:',dest.resolve())

if __name__=='__main__': main()
