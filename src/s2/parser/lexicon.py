"""Closed-class lexical resources for the witness-program parser (hand-written for this study; no learned labels)."""

SPEECH = {'say', 'tell', 'ask', 'explain', 'talk', 'speak', 'mention', 'yell', 'shout', 'whisper', 'reply', 'respond', 'answer',
          'announce', 'admit', 'suggest', 'joke', 'complain', 'apologize', 'apologise', 'thank', 'greet', 'argue', 'discuss',
          'describe', 'inform', 'warn', 'remind', 'insist', 'state', 'question', 'inquire', 'chat', 'converse', 'scream', 'mutter',
          'agree', 'disagree', 'confess', 'promise', 'order', 'command', 'demand', 'beg', 'invite', 'introduce', 'compliment',
          'insult', 'tease', 'scold', 'lecture', 'claim', 'reveal', 'declare', 'exclaim', 'comment', 'remark', 'note', 'report',
          'confirm', 'deny', 'propose', 'recommend', 'advise', 'instruct', 'request', 'plead', 'accuse', 'blame', 'criticize',
          'praise', 'congratulate', 'recite', 'read', 'sing', 'call', 'mock', 'correct', 'interrupt', 'assure', 'reassure',
          'convince', 'persuade', 'encourage', 'threaten', 'lie', 'gossip', 'brag', 'rant', 'babble', 'stutter', 'murmur',
          'express', 'refer', 'bring_up', 'point_out', 'wonder', 'guess', 'reason', 'object', 'whine', 'vent', 'chant', 'quote',
          'offer', 'volunteer', 'nag', 'yammer', 'ramble', 'recount', 'narrate', 'clarify', 'specify', 'elaborate', 'query'}
# 'lie' and 'read'/'call'/'offer'/'order' are ambiguous; they count as speech only with a clausal/topic complement.
SPEECH_NEEDS_CONTENT = {'lie', 'read', 'call', 'offer', 'order', 'object', 'note', 'state', 'question', 'report', 'correct',
                        'express', 'reason', 'guess', 'wonder', 'sing', 'refer', 'volunteer'}
COGNITION = {'think', 'know', 'realize', 'realise', 'believe', 'decide', 'remember', 'forget', 'understand', 'notice', 'learn',
             'discover', 'find_out', 'figure_out', 'assume', 'suspect', 'hope', 'wish', 'want', 'need', 'expect', 'imagine',
             'pretend', 'mean', 'feel', 'doubt', 'recognize', 'recognise', 'conclude', 'deduce', 'consider', 'plan', 'intend'}
PERCEPTION = {'see', 'watch', 'look', 'hear', 'listen', 'notice', 'observe', 'stare', 'glance', 'gaze', 'spot', 'overhear', 'peek'}
POSTURE = {'stand', 'sit', 'lie', 'lay', 'lean', 'kneel', 'crouch', 'squat', 'perch', 'rest'}
STATIVE = {'be', 'have', 'wear', 'hold', 'carry', 'stay', 'remain', 'own', 'contain', 'seem', 'appear', 'keep', 'wait', 'sleep',
           'hang', 'belong', 'live', 'hide'}
ASPECTUAL = {'start', 'begin', 'continue', 'keep', 'stop', 'finish', 'try', 'attempt', 'proceed', 'go_on', 'resume', 'cease',
             'manage', 'fail', 'refuse', 'decide', 'pretend', 'seem', 'appear', 'get', 'go', 'come', 'want', 'need', 'prepare',
             'struggle', 'tend', 'happen', 'hesitate', 'rush', 'hurry'}
NEG_ASPECT = {'fail', 'refuse', 'stop', 'cease', 'forget', 'avoid', 'decline', 'neglect'}
OBJECT_CONTROL = {'tell', 'ask', 'order', 'help', 'let', 'make', 'watch', 'see', 'force', 'want', 'allow', 'invite', 'urge',
                  'convince', 'persuade', 'beg', 'remind', 'teach', 'instruct', 'encourage', 'hear', 'have', 'get', 'warn',
                  'command', 'advise', 'cause', 'signal', 'motion', 'direct', 'show', 'notice', 'observe', 'catch', 'find'}
TRANSITION_PARTICLES = {'up', 'down', 'out', 'off', 'away', 'in', 'on', 'over', 'back', 'open', 'apart', 'through', 'around'}
TRANSITION = {'enter', 'leave', 'exit', 'open', 'close', 'shut', 'grab', 'take', 'give', 'hand', 'put', 'place', 'drop', 'throw',
              'pick', 'turn', 'arrive', 'depart', 'return', 'rise', 'fall', 'jump', 'hit', 'kiss', 'hug', 'push', 'pull', 'slam',
              'toss', 'pass', 'remove', 'set', 'lift', 'raise', 'lower', 'kick', 'punch', 'slap', 'knock', 'snatch', 'catch',
              'step', 'storm', 'burst', 'barge', 'hang_up', 'answer', 'spit', 'drink', 'eat', 'pour', 'press', 'click', 'switch',
              'start', 'stop', 'appear', 'disappear', 'collapse', 'faint', 'wake', 'get'}

CLOTHING = {'suit', 'dress', 'shirt', 'jacket', 'coat', 'hat', 'cap', 'tie', 'uniform', 'scrubs', 'scrub', 'gown', 'robe', 'pajamas',
            'pyjamas', 'sweater', 'hoodie', 'jeans', 'pants', 'trousers', 'shorts', 'skirt', 'glasses', 'sunglasses', 'scarf',
            'gloves', 'glove', 'shoes', 'shoe', 'boots', 'boot', 'apron', 'vest', 'tuxedo', 'tux', 'costume', 'helmet', 'mask',
            'labcoat', 't-shirt', 'tshirt', 'blouse', 'outfit', 'clothes', 'clothing', 'top', 'bikini', 'swimsuit', 'wig',
            'necklace', 'blazer', 'cardigan', 'sweatshirt', 'bathrobe', 'underwear', 'bra', 'socks', 'sock', 'heels', 'beanie',
            'bandana', 'headband', 'bowtie', 'turtleneck', 'overalls', 'raincoat', 'nightgown', 'lingerie', 'armor', 'veil',
            'tank', 'polo', 'plaid', 'attire', 'garment', 'garb', 'earrings', 'earring', 'bracelet', 'badge', 'towel', 'sling',
            'cast', 'bandage', 'headphones', 'earphones', 'backpack', 'purse'}
PERSON = {'man', 'woman', 'guy', 'girl', 'boy', 'lady', 'kid', 'baby', 'child', 'people', 'person', 'doctor', 'nurse', 'patient',
          'waiter', 'waitress', 'officer', 'detective', 'cop', 'friend', 'mother', 'father', 'mom', 'dad', 'son', 'daughter',
          'husband', 'wife', 'brother', 'sister', 'group', 'crowd', 'team', 'student', 'teacher', 'professor', 'surgeon',
          'intern', 'resident', 'suspect', 'victim', 'witness', 'lawyer', 'judge', 'priest', 'bartender', 'customer', 'guest',
          'stranger', 'gentleman', 'girlfriend', 'boyfriend', 'couple', 'gang', 'everyone', 'everybody', 'someone', 'somebody',
          'anyone', 'nobody', 'others', 'audience', 'driver', 'reporter', 'receptionist', 'clerk', 'agent', 'paramedic',
          'policeman', 'cops', 'parents', 'parent', 'family', 'kids', 'children', 'men', 'women', 'guys', 'girls', 'boys',
          'doctors', 'nurses', 'colleague', 'neighbor', 'neighbour', 'boss', 'assistant', 'secretary', 'chef', 'maid', 'butler',
          'guard', 'soldier', 'prisoner', 'inmate', 'actor', 'actress', 'singer', 'dancer', 'date', 'roommate', 'uncle', 'aunt',
          'grandmother', 'grandfather', 'grandma', 'grandpa', 'fiance', 'fiancee', 'bride', 'groom', 'coworker', 'employee',
          'janitor', 'therapist', 'psychiatrist', 'dentist', 'pilot', 'fireman', 'firefighter', 'coroner', 'examiner', 'captain'}
PLACE = {'room', 'kitchen', 'apartment', 'office', 'hallway', 'hall', 'hospital', 'bar', 'restaurant', 'street', 'elevator',
         'bedroom', 'bathroom', 'lab', 'laboratory', 'cafeteria', 'precinct', 'morgue', 'library', 'store', 'shop', 'house',
         'home', 'building', 'lobby', 'corridor', 'stairs', 'staircase', 'stairwell', 'balcony', 'park', 'garage', 'basement',
         'classroom', 'clinic', 'pharmacy', 'courtroom', 'cell', 'station', 'airport', 'church', 'theater', 'theatre', 'gym',
         'pool', 'beach', 'alley', 'rooftop', 'roof', 'yard', 'garden', 'porch', 'doorway', 'entrance', 'exit', 'cafe',
         'coffeehouse', 'diner', 'pub', 'club', 'hotel', 'studio', 'stage', 'backstage', 'closet', 'pantry', 'laundromat',
         'waiting', 'ward', 'icu', 'er', 'or', 'operating', 'interrogation', 'conference', 'living', 'dining', 'break',
         'locker', 'lounge', 'suite', 'cabin', 'tent', 'woods', 'forest', 'city', 'town', 'sidewalk', 'road', 'highway',
         'parking', 'lot', 'warehouse', 'bank', 'museum', 'school', 'university', 'campus', 'dorm', 'crime', 'scene', 'outside',
         'inside', 'upstairs', 'downstairs'}
BODY = {'hand', 'hands', 'arm', 'arms', 'head', 'face', 'eye', 'eyes', 'mouth', 'shoulder', 'shoulders', 'leg', 'legs', 'foot',
        'feet', 'hair', 'finger', 'fingers', 'lap', 'back', 'chest', 'knee', 'knees', 'neck', 'ear', 'ears', 'nose', 'lips',
        'lip', 'cheek', 'forehead', 'stomach', 'belly', 'waist', 'hip', 'hips', 'wrist', 'elbow', 'chin', 'throat', 'teeth',
        'tongue', 'palm', 'fist', 'thumb', 'toe', 'toes', 'body', 'side', 'eyebrow', 'eyebrows', 'brow'}

PREP_ROLE = {
    'to': 'goal', 'into': 'goal', 'onto': 'goal', 'toward': 'goal', 'towards': 'goal', 'at': 'location', 'in': 'location',
    'on': 'location', 'inside': 'location', 'outside': 'location', 'behind': 'location', 'beside': 'location', 'near': 'location',
    'under': 'location', 'underneath': 'location', 'over': 'location', 'above': 'location', 'by': 'location', 'across': 'path',
    'around': 'path', 'through': 'path', 'along': 'path', 'against': 'location', 'between': 'location', 'among': 'location',
    'from': 'source', 'off': 'source', 'out': 'source', 'with': 'with', 'about': 'topic', 'of': 'topic', 'for': 'beneficiary',
    'as': 'role', 'like': 'manner', 'during': 'time', 'next': 'location', 'down': 'path', 'up': 'path', 'past': 'path',
    'upon': 'location', 'within': 'location', 'without': 'without', 'below': 'location', 'beneath': 'location', 'after': 'time',
    'before': 'time', 'until': 'time', 'regarding': 'topic', 'concerning': 'topic', 'front': 'location', 'atop': 'location'}

# Temporal markers -> (relation of SUBORDINATE event to MAIN event, default layout of the subordinate event)
MARKERS = {
    'after': ('before', 'pre'), 'once': ('before', 'pre'), 'before': ('after', 'post'), 'until': ('ends_at', 'post'),
    'while': ('overlap', 'in'), 'as': ('overlap', 'in'), 'when': ('anchor', 'in|pre'), 'whilst': ('overlap', 'in'),
    'since': ('cause', 'in|pre'), 'because': ('cause', 'in|pre'), 'if': ('condition', 'none'), 'although': ('concession', 'in'),
    'though': ('concession', 'in'), 'so': ('result', 'in'), 'unless': ('condition', 'none'), 'whenever': ('anchor', 'in'),
    'till': ('ends_at', 'post')}

MALE_PRON = {'he', 'him', 'his', 'himself'}
FEMALE_PRON = {'she', 'her', 'hers', 'herself'}
PLURAL_PRON = {'they', 'them', 'their', 'theirs', 'themselves'}
NEUTER_PRON = {'it', 'its', 'itself'}
REFLEXIVE = {'himself', 'herself', 'themselves', 'itself'}
PERSONAL = MALE_PRON | FEMALE_PRON | PLURAL_PRON | NEUTER_PRON
INDEFINITE = {'something', 'someone', 'somebody', 'anything', 'anyone', 'everything', 'everyone', 'everybody', 'nothing',
              'nobody', 'one', 'other', 'another', 'others', 'each'}
NEGATORS = {'not', "n't", 'never', 'no', 'neither', 'nor'}
QUANT = {'both', 'all', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'several', 'many', 'few', 'some',
         'multiple', 'couple', 'pair', 'a', 'an', 'one', 'each', 'every', 'either', 'dozen'}
MALE_NOUNS = {'man', 'guy', 'boy', 'gentleman', 'father', 'dad', 'son', 'husband', 'brother', 'boyfriend', 'uncle', 'grandfather',
              'grandpa', 'groom', 'waiter', 'policeman', 'fireman', 'actor', 'priest', 'butler'}
FEMALE_NOUNS = {'woman', 'girl', 'lady', 'mother', 'mom', 'daughter', 'wife', 'sister', 'girlfriend', 'aunt', 'grandmother',
                'grandma', 'bride', 'waitress', 'actress', 'maid'}
PLURAL_PERSON = {'people', 'group', 'crowd', 'team', 'couple', 'gang', 'others', 'audience', 'parents', 'family', 'kids',
                 'children', 'men', 'women', 'guys', 'girls', 'boys', 'doctors', 'nurses', 'cops', 'everyone', 'everybody'}
