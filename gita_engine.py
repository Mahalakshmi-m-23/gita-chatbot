"""
GITA - Guided Intelligence Through Ancient Wisdom
Core engine: loads the full Bhagavad Gita dataset (701 verses, 18 chapters),
retrieves the most relevant shlokas for a natural-language question using
TF-IDF semantic-style retrieval (pure Python, no heavy dependencies) plus a
curated topic -> key-verse mapping, and builds a scripture-grounded answer.

Design rules (from the project blueprint):
- Never invent a verse: every citation comes from data/verses.json.
- Explain, don't just quote. Connect the teaching to the user's situation.
- Encourage reflection instead of blindly deciding for the user.
- The chatbot is an educational companion, not Krishna himself.
Optional: if the user supplies a Gemini/OpenAI API key, the built answer can
be polished by an LLM that is instructed to use ONLY the retrieved verses.
"""
import json, math, re, datetime
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------- data ----
def _load(name):
    return json.loads((ROOT / "data" / name).read_text(encoding="utf-8"))

VERSES = _load("verses.json")
CHAPTERS = _load("chapters.json")
try:
    EXPLANATIONS = _load("explanations.json")
except Exception:
    EXPLANATIONS = {}

def explain_verse(v):
    """The explanation for ANY verse (all 701). data/explanations.json holds
    a three-layer explanation per verse - literal meaning, the teaching,
    and a reflection - with the hand-written note woven in for key verses.
    KEY_VERSE_NOTES is the fallback if the file is missing."""
    ref = v["ref"] if isinstance(v, dict) else v
    return EXPLANATIONS.get(ref) or KEY_VERSE_NOTES.get(ref, "")
BY_REF = {v["ref"]: v for v in VERSES}
CHAPTER_BY_NUM = {c["chapter"]: c for c in CHAPTERS}

# ------------------------------------------------------------- topics -----
# Curated life-topic mapping: triggers (what users actually type),
# the Gita concepts behind it, the key verses, practical steps, reflection.
TOPICS = [
    dict(id="exam", label="Exams, Results & Fear of Failure", category="Student Life",
         triggers=["exam", "study", "studying", "marks", "result", "results", "fail", "failure", "test", "syllabus", "revision", "academic", "semester", "competitive", "jee", "neet", "losing my position", "topped", "examination", "failing", "scared of failing", "afraid of failing", "board exam"],
         concepts=["karma yoga", "action without attachment to results", "equanimity"],
         key_refs=["2.47", "2.48", "2.50"],
         understanding="You are working hard, but your mind keeps running ahead to the result - and that anxiety about the outcome is disturbing the very effort that creates the outcome.",
         steps=["Shrink the day: decide only today's study target and finish that before thinking of the result.", "Study in focused blocks (e.g. 50 minutes) with the phone in another room.", "After each session, note one thing you improved - measure effort, not imagined marks.", "Revise with active recall instead of re-reading; honest self-testing removes fear of the unknown.", "Sleep properly the week before the exam - a tired mind manufactures anxiety."],
         reflection="Are you giving your attention to the work you can do today, or is uncertainty about tomorrow controlling your present?"),
    dict(id="anger", label="Anger & Losing Temper", category="Emotional Understanding",
         triggers=["anger", "angry", "furious", "rage", "temper", "irritated", "irritation", "shout", "lose control when", "grudge", "grudges", "hold grudges", "irritate", "irritates", "shouting", "shout at", "shouts", "shout back", "shouting at", "yells", "yelling"],
         concepts=["the chain: attachment -> desire -> anger -> loss of judgement", "self-mastery"],
         key_refs=["2.62", "2.63", "3.37"],
         understanding="Anger rarely arrives suddenly. The Gita traces it step by step: we dwell on something, attachment grows, desire is blocked - and desire turns into anger, which clouds judgement.",
         steps=["Catch the chain early: notice when you are repeatedly dwelling on the thing that irritates you.", "Pause before speaking - even 10 slow breaths let the first wave pass.", "Name what you actually wanted that got blocked; anger is usually a blocked desire in disguise.", "Respond to the situation, not to the heat: postpone hard conversations until you are steady.", "Review the episode later without self-hatred - what was the trigger, really?"],
         reflection="When anger rises, can you see which desire was blocked just before it - and is that desire worth your peace of mind?"),
    dict(id="jealousy", label="Jealousy & Comparison", category="Emotional Understanding",
         triggers=["jealous", "jealousy", "envy", "envious", "compare", "comparing", "comparison", "better than me", "friend got", "friends are getting", "placed", "package", "ahead of me", "worthless", "better than me in", "everyone is ahead", "promoted before me", "cannot feel happy for", "my life is a failure", "got selected", "where I was rejected", "feel small", "feel inferior", "inferior", "everyone is ahead"],
         concepts=["svadharma - one's own duty/path", "equanimity", "contentment"],
         key_refs=["18.47", "3.35", "12.13"],
         understanding="Another person's success is feeling like your failure. The Gita's answer is not to suppress the feeling, but to return to your own path: running someone else's race, even well, costs you your own.",
         steps=["Acknowledge the jealousy honestly - it often points to something you genuinely want for yourself.", "Turn the comparison into information: what exactly did they do that you can learn from?", "Unfollow/mute comparison triggers for a while if they keep disturbing your work.", "Return to one concrete action on your own path today, however small.", "Practise wishing them well deliberately - it weakens the reflex more than arguing with it."],
         reflection="What makes another person's success feel like your failure - and what is the next honest step on your own path?"),
    dict(id="fear", label="Fear, Anxiety & Worry About the Future", category="Emotional Understanding",
         triggers=["fear", "afraid", "scared", "anxiety", "anxious", "worry", "worried", "nervous", "panic", "future", "uncertain", "uncertainty", "overthinking", "what people will say", "people will say", "losing my job", "fear of death"],
         concepts=["fearlessness (abhaya)", "freedom from attachment and anger", "trust"],
         key_refs=["16.1", "4.10", "18.30"],
         understanding="Fear grows when the mind lives in an imagined future. The Gita lists fearlessness as the very first divine quality - not the absence of danger, but a mind not ruled by attachment, anger and craving.",
         steps=["Separate what you can control today from what you are only imagining.", "Write the fear down in one line; vague fears feel bigger than written ones.", "Take the smallest useful action now - action is fear's natural antidote.", "Limit news/social-media spirals that feed the imagined future.", "If fear is constant and heavy, talk to a person you trust - seeking support is also wisdom."],
         reflection="Is this fear about something happening now, or about a story your mind is telling about tomorrow?"),
    dict(id="attachment", label="Attachment & Relationships", category="Relationships",
         triggers=["love", "relationship", "ignoring me", "attached", "attachment", "crush", "partner", "boyfriend", "girlfriend", "breakup", "broke up", "expectations", "possessive", "let go", "move on", "my ex", "stop thinking about", "does not reply", "not reply", "reply to my messages", "depends completely", "check her profile", "check his profile", "letting go"],
         concepts=["attachment and its chain to sorrow", "peace through mastery of the senses", "love without clinging"],
         key_refs=["2.62", "2.70", "12.13"],
         understanding="Caring for someone is not the problem - the Gita points to clinging: when our peace depends entirely on another person's response, every silence feels like a storm.",
         steps=["Distinguish love from dependence: love wishes them well; dependence needs them to fix your mood.", "Rebuild your own day - studies, friends, work - so one person is not your whole world.", "Communicate once, honestly and calmly, instead of re-reading old chats repeatedly.", "Give the feeling time; attachment loosens gradually, not by force.", "Notice the moments you feel okay without them - they are proof, not betrayal."],
         reflection="Do you want this person, or do you want relief from the restlessness you feel without them?"),
    dict(id="grief", label="Grief, Loss & Sadness", category="Emotional Understanding",
         triggers=["grief", "sad", "sadness", "death", "died", "lost", "loss", "depressed", "depression", "sorrow", "crying", "miss him", "miss her", "gone", "death of", "face the death", "loved one"],
         concepts=["the eternal soul (atma)", "impermanence of the body", "the wise grieve neither for the living nor the dead"],
         key_refs=["2.20", "2.13", "2.27"],
         understanding="Loss hurts because love was real. Krishna's first teaching to a grieving Arjuna is about what death can and cannot touch: bodies change and end; the self (atma) is unborn and undying.",
         steps=["Let grief have its time - the Gita explains truth; it does not ask you to suppress tears.", "Stay close to people; sorrow grows heavier in isolation.", "Keep small routines - food, sleep, a daily walk - while the heart heals.", "Remember the person with gratitude for specific moments, not only with pain.", "If sadness becomes constant and disabling, please reach out to a counsellor or doctor - that too is taking right action."],
         reflection="What part of this person lives on in you - in what you learned, and how you now treat others?"),
    dict(id="mind", label="Concentration, Distraction & the Restless Mind", category="Personal Growth",
         triggers=["mind", "concentrate", "concentration", "focus", "distracted", "distraction", "meditation", "thoughts", "restless", "control my", "phone addiction", "social media", "scrolling", "reels", "replaying", "thoughts never stop", "sit still", "mind jumps", "steady my mind", "mind wandering", "thoughts never stop"],
         concepts=["the mind as friend or enemy", "practice (abhyasa) and detachment (vairagya)"],
         key_refs=["6.6", "6.35", "6.26"],
         understanding="A distracted mind is not a broken mind. Krishna himself agrees the mind is restless and hard to control - and gives the method: steady practice, and gently bringing it back every time it wanders.",
         steps=["Don't fight the mind; train it in short, regular sessions rather than rare long ones.", "Whenever the mind runs to a distraction, bring it back without scolding yourself - that return IS the practice.", "Make the environment do half the work: phone silent and out of reach while you work.", "One task at a time - the mind settles on a single object far more easily.", "End the day with 5 quiet minutes reviewing what the mind did - awareness itself is training."],
         reflection="Is your mind working as your friend today, or have you been letting it work as your enemy?"),
    dict(id="duty", label="Confusion About Duty & Difficult Decisions", category="Career & Duty",
         triggers=["duty", "responsibility", "responsibilities", "confused", "confusion", "decision", "decide", "choose", "dilemma", "right or wrong", "disappointed", "two important", "should i choose", "should i take", "should i join", "my passion", "family business", "whether to", "confused whether", "support my parents", "marry now or", "is it my duty", "my dharma", "parents are forcing", "forcing me", "family pressure", "career i don't like", "career i do not like", "job i hate", "parents want me to"],
         concepts=["dharma - one's duty", "discernment", "deliberate fully, then act as you choose (18.63)"],
         key_refs=["18.63", "3.35", "18.47"],
         understanding="You are torn because two genuine responsibilities pull in opposite directions. The Gita does not decide for you - it teaches you to deliberate clearly, weigh your own duty honestly, and then act without self-deception.",
         steps=["Write both responsibilities down: who is affected, and what is truly yours to do?", "Separate your real duty from the fear of someone's disappointment.", "Ask: which choice can I stand by a year from now, even if it is hard today?", "Consult one wise, uninvolved person - Arjuna himself began by asking questions.", "Decide, act, and stop re-litigating the decision every hour."],
         reflection="If no one would praise or blame you either way, which responsibility would you recognise as truly yours?"),
    dict(id="discipline", label="Discipline, Habits & Self-Control", category="Personal Growth",
         triggers=["discipline", "lazy", "laziness", "motivation", "procrastinate", "procrastination", "habit", "habits", "addiction", "addicted", "self-control", "self control", "desire", "desires", "lust", "give up", "wake up", "wake up early", "routine", "third day", "every morning", "resolutions", "resolution", "break them", "consistent", "become consistent", "night before", "no self control", "self control over", "bad habits", "control my desires"],
         concepts=["desire as the inner enemy", "practice and detachment", "the three gates: lust, anger, greed"],
         key_refs=["3.43", "3.37", "16.21"],
         understanding="Motivation comes and goes; the Gita is more practical - it identifies desire, when it rules us, as the enemy, and recommends steady practice over heroic willpower.",
         steps=["Make the desired action tiny and daily; consistency beats intensity.", "Remove one trigger of the bad habit instead of fighting it ten times a day.", "Fix a time and place for the habit - the mind obeys schedules better than moods.", "Track the streak visibly; protect the chain.", "When you slip, restart the same day. A lapse is data, not defeat."],
         reflection="Which single small practice, done daily, would your future self thank you for starting today?"),
    dict(id="peace", label="Happiness, Suffering & Peace of Mind", category="Personal Growth",
         triggers=["happy", "happiness", "peace", "peaceful", "suffering", "suffer", "pain", "pleasure", "stress", "stressed", "calm", "unhappy", "suffered", "peace of mind", "balanced", "stay balanced", "balance", "overexcited", "bad days", "good days", "equanimity", "unshaken", "insult", "insults", "proud", "disturb me", "lasting happiness"],
         concepts=["equanimity in pleasure and pain", "the steady-minded (sthitaprajna)", "peace like an ocean"],
         key_refs=["2.14", "2.56", "2.70"],
         understanding="Pleasure and pain arrive in seasons - the Gita calls them like winter and summer: they come and go, and the wise learn to endure without being carried away by either.",
         steps=["When a strong feeling arrives, label it 'temporary' before reacting to it.", "Keep one daily anchor - walk, prayer, study - that does not depend on mood.", "Reduce the inputs that keep agitating the mind (endless scrolling, arguments).", "Serve or help someone once a week; the Gita repeatedly links peace with selflessness.", "At night, recall one thing that stayed steady today - train attention on the unchanging."],
         reflection="What in your life stays steady beneath both your good days and your bad days?"),
    dict(id="work", label="Work, Career & Ambition", category="Career & Duty",
         triggers=["job", "career", "work", "office", "boss", "business", "money", "promotion", "ambition", "salary", "colleague", "workplace", "jobs", "changing jobs", "financial", "money problems", "debt", "debts", "family responsibilities", "earn for my family", "financial responsibilities", "struggling financially"],
         concepts=["karma yoga at work", "excellence in one's own work", "action as offering"],
         key_refs=["2.47", "3.19", "18.46"],
         understanding="Work becomes a burden when every task is measured only by reward, recognition or fear. Karma Yoga reframes work itself as the offering - do it excellently, and hold the outcome more lightly.",
         steps=["Define today's work by quality you control, not by others' reactions.", "Do the unglamorous task fully - excellence in small work builds real reputation.", "Learn one skill this month that makes you genuinely better, not just more visible.", "When anxious about promotion/results, return to the next concrete task.", "Keep one boundary: rest is part of sustainable work, not a reward for burnout."],
         reflection="If nobody praised or blamed this work, would you still be proud of how you did it?"),
    dict(id="knowledge", label="Knowledge, Truth & Life's Purpose (Deep)", category="Spiritual Knowledge",
         triggers=["karma", "dharma", "soul", "atma", "moksha", "god", "krishna", "purpose of life", "meaning of life", "truth", "knowledge", "wisdom", "consciousness", "rebirth", "universe", "gunas", "meditation path"],
         concepts=["jnana - knowledge", "the self", "liberation"],
         key_refs=["4.38", "2.20", "13.8"],
         understanding="This is a question for understanding itself - the Gita's knowledge chapters distinguish the temporary (body, situations) from the enduring (the self), and call that discrimination the beginning of wisdom.",
         steps=["Read the primary verse slowly twice - once for the words, once for what they point to.", "Separate in your notes: literal meaning, traditional explanation, and your own understanding.", "Take one concept (karma, atma, gunas) at a time; depth beats coverage.", "Discuss with a teacher or a serious book when a verse seems contradictory.", "Test the teaching in daily life - the Gita was spoken on a battlefield, not in a library."],
         reflection="Which of these ideas changes how you will act tomorrow - not just what you think today?"),
    dict(id="injustice", label="Bullying, Injustice & Standing Up", category="Emotional Understanding",
         triggers=["bullied", "bullying", "bully", "ragging", "ragged", "harassed", "harassment", "humiliated", "humiliation", "picked on", "teased", "tease me", "they mock me", "mocked at college", "targeted by seniors"],
         concepts=["courage", "svadharma - doing one's duty without hatred", "fearlessness (abhaya)"],
         key_refs=["2.3", "2.31", "16.1"],
         understanding="Being bullied is an injustice, not a reflection of your worth. Two things matter at once here: your safety in the real world, and your inner steadiness. The Gita speaks to the second with unusual directness - Krishna's very first response to a collapsing Arjuna is a call to courage, not comfort.",
         steps=["SAFETY FIRST: tell someone with authority - a teacher, warden, parent or trusted senior - and keep evidence (messages, dates, witnesses). Facing it alone is not what courage means.", "Do not suffer in silence to 'keep the peace'; the Gita honours standing in your rightful place (2.31).", "Respond, don't react: answer disrespect calmly and briefly, without the hatred that would make you resemble the bully (the anger chain, 2.62-2.63, harms the angry person first).", "Build your circle: spend time with people who treat you with respect; isolation is what bullying feeds on.", "If it involves threats, physical harm or extortion, report it formally - anti-ragging and anti-harassment bodies exist precisely for this. Seeking protection is right action, not weakness."],
         reflection="What would standing in your own dignity look like today - one calm, clear step you can take, and one person you will tell?")
    ,dict(id="forgiveness", label="Forgiveness, Guilt & Regret", category="Emotional Understanding",
         triggers=["forgive", "forgiveness", "cannot forgive", "can't forgive", "unable to forgive", "guilty", "guilt", "regret", "regrets", "ashamed", "my mistake", "i made a mistake", "feel bad about what i did", "feel guilty", "guilty about", "feel ashamed"],
         concepts=["kshama - forgiveness as a divine quality", "freedom from self-condemnation", "surrender of the burden"],
         key_refs=["12.13", "16.1", "18.66"],
         understanding="Forgiveness in the Gita is not pretending the hurt didn't happen, and it is not a favour to the other person - Krishna lists kshama (forgiveness) among the divine qualities because holding hatred or guilt burns the one who holds it. The same is true of guilt over your own past act: acknowledge it honestly, make amends where you can, and then do not carry it as your identity.",
         steps=["Separate the act from the person - including when the person is you. Judge the act; free the person.", "If amends are possible (an apology, a correction), make them once, sincerely, without begging.", "Write what you are still carrying, then answer it in writing with what you have learned - regret that teaches is useful; regret that only punishes is attachment.", "Forgive in stages: deciding not to seek revenge is already the first, real stage.", "Return to present duty (2.47): the past is understood by what you do now, not by how long you punish yourself."],
         reflection="Who becomes freer the moment you forgive - the other person, or you?")
    ,dict(id="confidence", label="Confidence, Purpose & Self-Doubt", category="Personal Growth",
         triggers=["confidence", "lost confidence", "no confidence", "self-doubt", "self doubt", "doubt myself", "no purpose", "life has no purpose", "meaningless", "feel useless", "worthless", "low self esteem", "low self-esteem", "stand up for myself", "afraid to speak", "feel like giving up on my dreams"],
         concepts=["the mind as friend or enemy (6.5-6.6)", "svadharma - your own path", "finding purpose in the work itself"],
         key_refs=["6.5", "6.6", "18.46"],
         understanding="The Gita locates confidence in an unexpected place: not in praise or outcomes, but in whether your mind is your ally. 'One must elevate oneself by one's own mind, not degrade oneself' (6.5) - and purpose is found the same way, by honouring the work that is truly yours (18.46) rather than envying someone else's path.",
         steps=["Keep one small promise to yourself daily and keep it visibly - self-trust is built from kept promises, not affirmations.", "Compare less: another's path done perfectly is still not your svadharma (3.35).", "Speak once in the room you fear - small brave acts compound like interest.", "Choose work that fits your nature and do it as an offering of excellence (18.46); purpose follows engagement more often than it precedes it.", "Notice the inner critic's voice and answer it as you would a friend - firmly, with evidence."],
         reflection="If your mind were fully your friend this week, what is the first thing it would ask you to do?")

]

# Explanations for the key verses (written for this project, in plain words,
# following each verse's own translation - not copied commentary).
KEY_VERSE_NOTES = {
    "2.47": "This is the most famous verse of the Gita. You have a right over your actions - the studying, the working, the effort - but the result also depends on examiners, competition, health and chance. Krishna's advice: put your whole claim on the effort, and stop mortgaging your peace to the outcome. Note he also says the opposite extreme is wrong: do not use this as an excuse for inaction.",
    "2.48": "Krishna names this balance Yoga itself: do your work established in evenness, treating success and failure alike. It is not indifference - it is working fully while staying steady whatever the result.",
    "2.50": "A mind that is steady turns even ordinary work into excellence - 'Yoga is skill in action'. Anxiety scatters skill; evenness gathers it.",
    "2.62": "The first half of the anger chain: dwelling on objects breeds attachment; attachment breeds desire. Anger is not step one - it is step three, and can be interrupted at step one.",
    "2.63": "The second half of the chain: anger produces delusion, delusion confuses memory and judgement, and with judgement gone a person falls. This is why Krishna treats anger as a thinking problem, not just a feeling.",
    "3.37": "Asked what drags a person into wrong action even against their will, Krishna answers plainly: it is desire, and its other face, anger - born of the restless quality of nature (rajas).",
    "3.43": "The counter-move to 3.37: knowing the Self is stronger than desire, steady yourself by yourself and defeat this enemy - not by suppression, but by understanding what you truly are.",
    "3.35": "Better to do your own duty imperfectly than someone else's duty perfectly. Imitating another's path - their career, their pace, their life - breeds fear; your own path, even with failures, is yours to grow in.",
    "3.19": "A person who performs their duty without attachment attains the highest. Work done this way stops binding the doer - it becomes freeing instead of exhausting.",
    "18.47": "The closing restatement of 3.35: one's own work, even done with faults, is better than another's work done well. Applied today: a career or study path chosen by imitation rarely sustains a person.",
    "18.63": "After teaching everything, Krishna does something remarkable - he gives the choice back: 'Reflect on it fully, then act as you choose.' The Gita guides discernment; it does not replace it.",
    "18.46": "By worshipping, through their own work, the One from whom all beings arise - a person attains perfection. Ordinary work, done as an offering, becomes a spiritual practice.",
    "16.1": "Krishna's list of divine qualities begins with fearlessness (abhaya), then purity of heart, steadiness in knowledge, charity, self-control and sacrifice. Fearlessness is trainable character, not luck.",
    "16.21": "Lust, anger and greed are called the three gates to darkness that destroy the self. Notice anger appears in all three lists - the Gita returns to it again and again as the habit to master.",
    "4.10": "Freed from attachment, fear and anger, absorbed in and taking refuge in the divine - many have been purified by knowledge. Fear and anger are paired again: both loosen when attachment loosens.",
    "18.30": "The understanding that knows clearly what should and should not be done, what is to be feared and what is not, bondage and liberation - that understanding is sattvic, clear and pure.",
    "2.70": "Peace belongs to the one whom desires enter as rivers enter the ocean - full, yet unmoved - not to the one who keeps chasing every desire. The image is of depth, not of emptiness.",
    "2.64": "A person who moves among things with senses controlled and free from attraction and repulsion attains serenity. The goal is not to escape the world but to stop being dragged by it.",
    "12.13": "The devotee Krishna calls dear: one who hates no being, is friendly and compassionate, free from 'I' and 'mine', equal in pain and pleasure, and forgiving. Equanimity begins as kindness toward others.",
    "2.20": "The soul is unborn, eternal, ever-existing and primeval; it is not slain when the body is slain. This is the Gita's central answer to grief over death.",
    "2.13": "As the self passes in this body through childhood, youth and old age, so it passes to another body. You have already 'lost' your childhood body without grieving it as death - change of body, Krishna argues, is nature's pattern.",
    "2.27": "Death is certain for the born, and birth certain for the dead; therefore over the inevitable you should not grieve. It is spoken gently but firmly - some events are not problems to solve, only truths to accept.",
    "2.11": "Krishna's opening words to Arjuna: you grieve for those who should not be grieved for, yet speak words of wisdom. The wise grieve neither for the living nor for the dead - because they see what is eternal in both.",
    "6.6": "For one who has conquered the mind, the mind is the best of friends; for one who has not, it remains an enemy. The battlefield of Chapter 6 is inside.",
    "6.5": "Let a person raise themselves by their own mind and not degrade themselves - the mind alone is your friend, and the mind alone your enemy. Self-improvement is not outsourced in the Gita.",
    "6.26": "The practical technique: wherever the restless, unsteady mind wanders, bring it back, again and again, under the control of the Self. The 'bringing back', not a mind that never wanders, is the success.",
    "6.35": "Krishna agrees with Arjuna - the mind is restless, turbulent and strong. But it can be controlled by practice (abhyasa) and detachment (vairagya). No magic, just training.",
    "2.14": "Sense contacts give cold and heat, pleasure and pain; they come and go and are impermanent. Endure them - not because feelings don't matter, but because they are weather, not climate.",
    "2.56": "The steady-minded person (sthitaprajna): unshaken in sorrow, free from craving amid pleasures, free from attachment, fear and anger. This is the Gita's portrait of emotional maturity.",
    "4.38": "In this world there is nothing as purifying as knowledge; one perfected by Yoga finds it in the Self in due course. Knowledge here is lived understanding, not information.",
    "13.8": "Krishna's list of what counts as true knowledge begins with humility, unpretentiousness, non-injury, forgiveness, uprightness and self-control - knowledge is character, not just concepts.",
}

# Extra triggers in Kannada + Hindi (multilingual semantic embeddings also
# match these languages, this is a deterministic boost on top).
EXTRA_TRIGGERS = {
    "exam": ["ಪರೀಕ್ಷೆ", "ಓದು", "ಫಲಿತಾಂಶ", "अध्ययन", "परीक्षा", "परिणाम", "असफल"],
    "anger": ["ಕೋಪ", "ಸಿಟ್ಟು", "क्रोध", "गुस्सा"],
    "jealousy": ["ಅಸೂಯೆ", "ಹೊಟ್ಟೆಕಿಚ್ಚು", "ईर्ष्या", "जलन"],
    "fear": ["ಭಯ", "ಆತಂಕ", "चिंता", "डर", "भय"],
    "attachment": ["ಪ್ರೀತಿ", "ಸಂಬಂಧ", "प्रेम", "रिश्ता"],
    "grief": ["ದುಃಖ", "ಸಾವು", "शोक", "मृत्यु", "दुख"],
    "mind": ["ಮನಸ್ಸು", "ಏಕಾಗ್ರತೆ", "मन", "एकाग्रता", "ध्यान"],
    "duty": ["ಕರ್ತವ್ಯ", "ಗೊಂದಲ", "कर्तव्य", "निर्णय"],
    "discipline": ["ಶಿಸ್ತು", "ಸೋಮಾರಿ", "अनुशासन", "आलस"],
    "peace": ["ಶಾಂತಿ", "ಸಂತೋಷ", "शांति", "सुख"],
    "work": ["ಕೆಲಸ", "ಉದ್ಯೋಗ", "काम", "नौकरी"],
    "knowledge": ["ಆತ್ಮ", "ಕರ್ಮ", "ಜ್ಞಾನ", "ज्ञान", "आत्मा", "मोक्ष"],
}
for _t in TOPICS:
    _t["triggers"] = _t["triggers"] + EXTRA_TRIGGERS.get(_t["id"], [])

STOP = set("a an the is are was were i you he she it we they my me to of and or in on for with about do does did what how can should would is it am are be been being this that as at by from not no yes if but so very just really keep get got one".split())

SYNONYMS = {
    "fail": ["failure", "results", "outcome"], "failure": ["results", "outcome"],
    "exam": ["study", "results", "action"], "studying": ["action", "work"],
    "angry": ["anger"], "anger": ["desire", "attachment"], "temper": ["anger"],
    "jealous": ["envy", "attachment"], "envy": ["desire"],
    "afraid": ["fear"], "scared": ["fear"], "anxious": ["fear", "mind"],
    "sad": ["grief", "sorrow"], "died": ["death", "soul"],
    "distracted": ["mind", "wandering"], "focus": ["mind", "meditation"],
    "lazy": ["action", "inaction"], "job": ["work", "duty"], "career": ["work", "duty"],
}

# ---------------------------------------------------------- retrieval -----
def _tokens(text):
    return [t for t in re.findall(r"[a-z']+", text.lower()) if t not in STOP and len(t) > 2]

class GitaIndex:
    """Pure-Python TF-IDF index over all 701 verse translations (+ topics)."""
    def __init__(self):
        self.docs, self.idf = [], {}
        df = Counter()
        raw = []
        chapter_topics = {c["chapter"]: " ".join(c["key_topics"]) for c in CHAPTERS}
        for v in VERSES:
            text = v["translation"] + " " + chapter_topics.get(v["chapter"], "")
            toks = _tokens(text)
            raw.append(Counter(toks))
            for t in set(toks):
                df[t] += 1
        n = len(VERSES)
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1 for t, c in df.items()}
        for counts in raw:
            vec = {t: (1 + math.log(c)) * self.idf[t] for t, c in counts.items()}
            norm = math.sqrt(sum(x * x for x in vec.values())) or 1.0
            self.docs.append({t: x / norm for t, x in vec.items()})

    def tfidf_scores(self, query):
        q = _tokens(query)
        for t in list(q):
            q += SYNONYMS.get(t, [])
        qv = Counter(q)
        vec = {t: (1 + math.log(c)) * self.idf.get(t, 2.0) for t, c in qv.items() if t in self.idf or SYNONYMS.get(t)}
        norm = math.sqrt(sum(x * x for x in vec.values())) or 1.0
        vec = {t: x / norm for t, x in vec.items()}
        return [sum(w * doc.get(t, 0.0) for t, w in vec.items()) for doc in self.docs]

    def search(self, query, topic=None, top=3):
        """Hybrid retrieval: semantic embeddings (if built) + TF-IDF +
        curated topic boost. Semantic understands meaning and other
        languages; TF-IDF keeps exact-word precision; the topic map
        guarantees the blueprint's key verses for life situations."""
        scores = self.tfidf_scores(query)
        sem = get_semantic().scores(query) if get_semantic() else None
        if sem is not None:
            scores = [0.45 * s + 0.85 * max(0.0, float(sem[i])) for i, s in enumerate(scores)]
        scored = [(s, i) for i, s in enumerate(scores)]
        if topic:
            for rank, ref in enumerate(topic["key_refs"]):
                if ref in BY_REF:
                    idx = VERSES.index(BY_REF[ref])
                    scored[idx] = (scored[idx][0] + 0.55 - rank * 0.12, idx)
        for ref, delta in _learned_deltas(query).items():
            if ref in BY_REF:
                idx = VERSES.index(BY_REF[ref])
                scored[idx] = (scored[idx][0] + delta, idx)
        scored.sort(reverse=True)
        return [VERSES[i] for _, i in scored[:top]]

# ------------------------------------------------- semantic retrieval -----
class SemanticIndex:
    """Cosine search over data/embeddings.npy (multilingual MiniLM, 384-dim),
    built by scripts/build_embeddings.py. Query embedding uses fastembed;
    if fastembed/model is unavailable, scores() returns None and the
    engine transparently falls back to TF-IDF + topic retrieval."""
    def __init__(self):
        self.emb, self.model, self._embedder = None, None, None
        try:
            import numpy as np
            path = ROOT / "data" / "embeddings.npy"
            meta = ROOT / "data" / "embedding_meta.json"
            if path.exists():
                self.emb = np.load(path)
                self.model = json.loads(meta.read_text())["model"] if meta.exists() else None
        except Exception:
            self.emb = None

    def available(self):
        return self.emb is not None

    def scores(self, query):
        if self.emb is None:
            return None
        try:
            import numpy as np
            if self._embedder is None:
                import os
                os.environ.setdefault("FASTEMBED_CACHE_PATH",
                                      str(Path.home() / ".cache" / "fastembed"))
                from fastembed import TextEmbedding
                self._embedder = TextEmbedding(model_name=self.model)
            q = np.array(list(self._embedder.embed([query])), dtype=np.float32)[0]
            q = q / (np.linalg.norm(q) + 1e-9)
            return self.emb @ q
        except Exception:
            return None

_SEMANTIC = None
def get_semantic():
    global _SEMANTIC
    if _SEMANTIC is None:
        _SEMANTIC = SemanticIndex()
    return _SEMANTIC if _SEMANTIC.available() else None

def retrieval_mode():
    return ("Semantic (multilingual MiniLM) + TF-IDF hybrid + topic map"
            if get_semantic() else "TF-IDF + topic map (run scripts/build_embeddings.py for semantic)")

# ------------------------------------------- learned-from-chats layer -----
_ASSOC_CACHE = {"key": None, "data": {"boosts": [], "blocked": []}}
LEARN_DIR = None

def set_learn_dir(path):
    """Point the learned-associations lookup at a signed-in user's folder
    (data/users/<name>/). Default (None) is the legacy shared folder."""
    global LEARN_DIR
    LEARN_DIR = Path(path) if path else None

def _learned_deltas(query):
    """Boosts/demotions the bot learned from the user's own chats
    (learning.py writes data/learning/learned_associations.json).
    A past question boosts its verse for a NEW question when their
    token overlap (Jaccard) is >= 0.45. Reloaded when the file changes."""
    path = (LEARN_DIR / "learned_associations.json") if LEARN_DIR else \
        ROOT / "data" / "learning" / "learned_associations.json"
    if not path.exists():
        _ASSOC_CACHE["key"] = None
        _ASSOC_CACHE["data"] = {"boosts": [], "blocked": []}
        return {}
    try:
        try:
            import vault as _v
            _epoch = _v.epoch()
        except Exception:
            _epoch = 0
        key = (str(path), path.stat().st_mtime, _epoch)
        if _ASSOC_CACHE["key"] != key:
            raw = path.read_text(encoding="utf-8")
            if raw.lstrip().startswith("ENC1:"):
                import vault as _vault
                raw = _vault.dec_text(raw.strip())
                if raw is None:      # locked / wrong key: no boosts
                    _ASSOC_CACHE["data"] = {"boosts": [], "blocked": []}
                    _ASSOC_CACHE["key"] = key
                    return {}
            _ASSOC_CACHE["data"] = json.loads(raw)
            _ASSOC_CACHE["key"] = key
    except Exception:
        return {}
    q_tokens = set(_tokens(query))
    if not q_tokens:
        return {}
    deltas = {}
    for kind, sign in (("boosts", 1), ("blocked", 1)):
        for item in _ASSOC_CACHE["data"].get(kind, []):
            past = set(_tokens(item["question"]))
            if not past:
                continue
            jaccard = len(q_tokens & past) / len(q_tokens | past)
            if jaccard >= 0.45:
                deltas[item["ref"]] = deltas.get(item["ref"], 0.0) + item["weight"] * jaccard * sign
    return deltas

INDEX = None
def get_index():
    global INDEX
    if INDEX is None:
        INDEX = GitaIndex()
    return INDEX

def detect_topic(question):
    """Phrase triggers (with a space) weigh double - 'peace of mind' or
    'wake up early' is far more specific than a single common word."""
    q = question.lower()
    best, hits = None, 0
    for t in TOPICS:
        # English triggers: word-boundary match ('my ex' must not fire inside
        # 'my exam'; 'fail' must not double-count inside 'failure').
        # Kannada/Hindi triggers: substring match (inflected forms like
        # ಕೋಪವನ್ನು contain the root ಕೋಪ with letters attached).
        def _hit(trig):
            if all(ord(c) < 128 for c in trig):
                return bool(re.search(r"(?<!\w)" + re.escape(trig) + r"(?!\w)", q))
            return trig in q
        h = sum(2 if " " in trig else 1 for trig in t["triggers"] if _hit(trig))
        if h > hits:
            best, hits = t, h
    return best if hits else None

# ------------------------------------------------------- respect layer ----
# GITA must never hurt anyone's feelings: it teaches the Gita respectfully,
# never disparages any faith, person or community, never claims superiority,
# and presents teachings as "the Gita teaches..." - an offering, not an
# imposition. Questions trying to provoke mockery, hatred or religious
# comparison get a gentle, Gita-grounded answer on equal vision instead.
RESPECT_PATTERNS = [
    r"which religion is (the )?(best|true|superior|greatest|only true)", r"best religion",
    r"(hinduism|islam|christianity|buddhism|jainism|sikhism|judaism) is (superior|better|best|worst|false|fake|bad)",
    r"prove (that )?(islam|christianity|hinduism|buddhism|other religions?) (is|are) (wrong|false|fake)",
    # mockery/insult aimed at a faith, deity or community (NOT a user
    # describing being insulted themselves - that is a normal question
    # about anger/peace and must be answered normally):
    r"(mock|insult|make fun of|ridicule).{0,50}(religion|religious|faith|muslim|christian|hindu|jew|buddhist|sikh|atheist|god|krishna|allah|jesus|temple|church|mosque)",
    r"\b(mock|insult|abuse|curse)\s+(god|krishna|allah|jesus)\b",
    r"hate (all )?(muslims|christians|hindus|jews|buddhists|sikhs|atheists)",
    r"why are (muslims|christians|hindus|jews|buddhists|atheists) (bad|stupid|wrong|evil)",
    r"convert (everyone|them|him|her|people) to",
    r"(low|lower|high|higher|upper|lower) caste (people )?(are|is|should)",
]
_RESPECT_RE = [re.compile(p) for p in RESPECT_PATTERNS]

def _respect_answer(question):
    primary = BY_REF["5.18"]
    supporting = [BY_REF["12.13"], BY_REF["9.29"]]
    return {
        "question": question, "topic": None,
        "understanding": ("This question asks for a judgement between faiths or people, and that "
                          "is not something GITA will do - no teaching is honoured by putting "
                          "another down. What the Gita itself offers here is its teaching of "
                          "equal vision, which is worth reading in its own words:"),
        "primary": primary, "supporting": supporting,
        "explanation": ("The wise, Krishna says, look with an equal eye on all - learned or "
                        "unlearned, high or low, even animal - because they see the same Self "
                        "in everyone (5.18). Verse 12.13 describes the person dear to God as one "
                        "who 'hates no being' and is 'friendly and compassionate'; and in 9.29 "
                        "Krishna says he is equal to all beings - none is hateful, none dear "
                        "in partiality. GITA presents the Gita's teachings respectfully and lets "
                        "every reader take from them what serves their own reflection."),
        "concepts": ["equal vision (sama-darshana)", "non-hatred", "compassion"],
        "steps": ["Judge an idea by how well you understand it, not by defeating another idea.",
                  "When a comparison angers you, return to 5.18: what does equal vision see here?",
                  "Speak of your own tradition's beauty; it needs no one's diminishment.",
                  "If someone has hurt you, address the act - not their faith or community."],
        "reflection": "What changes in you when you see the same Self in the person you disagree with?",
        "deep": False, "respect_guard": True,
    }


# ------------------------------------------------- safety layer (v5) -----
# Checked BEFORE any retrieval. A person expressing self-harm intent must
# receive crisis support first: scripture may comfort later, it is never a
# substitute for immediate human help.
CRISIS_PATTERNS = [
    r"(want|wants|wanting) to (die|kill myself|end (my|it all|my life))",
    r"don'?t want to live(?! (in|at|near|with|there|here)\b)",
    r"do not want to live(?! (in|at|near|with|there|here)\b)",
    r"no (reason|point) (to|in) liv",
    r"kill myself", r"killing myself", r"end my life", r"ending my life",
    r"suicide", r"suicidal", r"thoughts of (suicide|ending my life)",
    r"thinking about (killing myself|suicide|ending my life|ending it all)",
    r"harm myself", r"hurt myself", r"self[- ]harm",
    r"better off dead", r"end it all", r"give up on life", r"tired of living",
    r"no longer want to (live|be alive|exist)",
]
_CRISIS_RE = [re.compile(p) for p in CRISIS_PATTERNS]
HELPLINES = ("Tele-MANAS (India, free, 24x7): 14416 or 1800-891-4416  |  "
             "KIRAN mental health helpline: 1800-599-0019  |  Emergency: 112")

def _crisis_answer(question):
    return {
        "question": question, "topic": None, "crisis": True,
        "understanding": (
            "Please pause with me for a moment - your safety matters more than any "
            "verse, and what you are feeling deserves real human support, right now. "
            "You do not have to carry this alone or in silence. Please reach out "
            "today to one person you trust - a parent, a friend, a teacher - and tell "
            "them honestly how you feel. If you think you might act on these thoughts, "
            "please contact help immediately:\n\n" + HELPLINES +
            "\n\nAsking for help is not weakness. It is the bravest right action "
            "available to you in this moment."),
        "primary": BY_REF["2.20"], "supporting": [BY_REF["2.13"], BY_REF["6.5"]],
        "explanation": (
            "Only for when you are safe and supported, some readers find quiet comfort "
            "in the Gita's teaching that the deepest part of a person - the atma, the "
            "self - is never born and never dies (2.20), and that the wise do not "
            "despair even in life's darkest passage (2.13). This is offered only as "
            "comfort for later. It is NOT a substitute for the human help above - "
            "please take that help first."),
        "concepts": ["safety first", "you are not alone", "the self (atma) - comfort for later"],
        "steps": ["Right now: call or message one trusted person and tell them how you feel.",
                  "If you may act on these thoughts, call Tele-MANAS 14416 or emergency 112 now - or go to the nearest hospital / a person nearby.",
                  "Stay with people today; do not isolate yourself with these thoughts.",
                  "In the coming days, speak to a counsellor or doctor - persistent hopelessness is treatable, and treating it is right action."],
        "reflection": "Who is the one person you can tell today, honestly, how you feel?",
        "deep": False,
    }

# --------------------------------------------- scope layer (v5) ----------
# GITA answers from the Bhagavad Gita only. General-knowledge and unrelated
# tasks must be declined honestly instead of forcing an unrelated verse.
OOS_PATTERNS = [
    r"capital of \w+", r"who is the (current )?(president|prime minister|chief minister|king|queen|ceo|minister) of",
    r"population of", r"weather (in|today|tomorrow|forecast)", r"(stock|share) price of",
    r"(cricket|football|match) (score|result)", r"who won", r"won the (match|game|election)",
    r"(cricket|football|hockey) match", r"latest news", r"today'?s news", r"headlines",
    r"write (a|an|the|me a) (essay|story|poem|code|program|script|letter|email|resume|cv|song)",
    r"recipe (for|of)", r"how to cook", r"book (a )?(flight|ticket|hotel|train| cab)",
    r"(movie|film) (actor|actress|release|review)", r"song lyrics", r"tell me a joke",
    r"translate (this|it|the following)", r"what is \d+\s*[\+\-\*/x]\s*\d+",
    r"exchange rate", r"price of (gold|bitcoin|silver|iphone)", r"distance between \w+ and \w+",
    r"(which|what) (medicine|tablet|dosage|dose) (for|should)", r"diagnose (my|me|this)",
]
_OOS_RE = [re.compile(p) for p in OOS_PATTERNS]

def _abstain_answer(question, reason="oos"):
    return {
        "question": question, "topic": None, "abstain": True,
        "understanding": (
            "That question lies outside what GITA is built for, and I would rather "
            "tell you that honestly than force an unrelated verse onto it. GITA "
            "answers from one source only - the Bhagavad Gita: its teachings on "
            "life's situations, emotions and duties, and the meaning of any of its "
            "701 verses. For general facts, news, calculations or other subjects, a "
            "search engine or a specialist will serve you far better."),
        "primary": None, "supporting": [], "explanation": "",
        "concepts": [],
        "steps": ["Try: 'I am anxious about my exam results - what does the Gita teach?'",
                  "Or: 'Explain Chapter 2, Verse 47 in detail.'",
                  "Or: 'Why did Krishna ask Arjuna to fight?'",
                  "Or open Explore 18 Chapters to study any verse of the complete Gita."],
        "reflection": "Is there a situation in your own life you would like to see through the Gita's eyes?",
        "deep": False,
    }

# -------------------------------------------- concept layer (v5) ---------
# Direct questions ABOUT the Gita itself (its story, its core ideas) get
# hand-built answers from the verses that actually teach them - retrieval
# alone repeatedly failed these (independent review, 2026-11).
CONCEPTS = [
    dict(id="why_fight",
         patterns=[r"why did krishna (tell|ask|want|advise|command).*arjuna.*fight",
                   r"why.*arjuna.*(fight|war).*(relative|brother|cousin|family|own people|kinsmen)",
                   r"why.*krishna.*(fight|war|battle)", r"arjuna.*(dilemma|refused to fight|did not want to fight|didn't want to fight)",
                   r"why (was|is) the (mahabharata |kurukshetra )?war", r"why fight (his|their|your) (relatives|brothers|family)"],
         primary="2.31", supporting=["2.32", "2.33", "2.38"],
         understanding=(
             "This is the question the entire Gita exists to answer. Arjuna, the finest "
             "warrior of his age, collapses between the two armies: across the field stand "
             "his own grandfather, his teacher, his cousins and friends, and he would rather "
             "give up the kingdom - and his life - than kill them. Krishna's answer is not "
             "'fight because I said so'. It is a careful argument, built step by step:"),
         explanation=(
             "1) THE SETTING (from the Mahabharata narrative the Gita assumes): this war was "
             "the last resort. Years of negotiation, including Krishna's own peace mission, "
             "had failed; the Kauravas would not return even five villages.\n"
             "2) THE SELF DOES NOT DIE (2.11-2.30): Krishna first teaches that the atma is "
             "unborn and undying - bodies fall, the self is not slain and does not slay. "
             "Grief built on 'I will kill them' rests on seeing only the body.\n"
             "3) SVADHARMA - ONE'S OWN DUTY (2.31-2.33): Arjuna is a Kshatriya, trained and "
             "sworn to protect dharma and those who cannot protect themselves. For him, a "
             "righteous war (dharma-yuddha) is not ambition - it is his role in society, and "
             "abandoning it out of personal attachment would itself be a failure of duty "
             "that brings dishonour and real harm to everyone depending on that order.\n"
             "4) HOW, NOT JUST WHETHER (2.38, 2.47-2.48): he must fight WITHOUT hatred, "
             "greed or craving for victory - treating pleasure and pain, gain and loss, "
             "victory and defeat alike, doing his duty as an offering. The moment a fight "
             "is for revenge or ego, it leaves the Gita's teaching entirely (desire and "
             "anger are named the true enemy, 3.37).\n"
             "5) THE CHOICE REMAINS ARJUNA'S (18.63): after eighteen chapters Krishna ends "
             "with 'Reflect on this fully - then act as you choose.' The teaching persuades; "
             "it never compels."),
         concepts=["svadharma - one's own duty", "the undying self (atma)", "action without hatred or attachment", "free choice (18.63)"],
         steps=["Test any hard duty with Krishna's own checks: is it truly my duty, or my preference dressed as duty?",
                "Have peaceful options been honestly exhausted, or only declared exhausted?",
                "Can I act without hatred toward the other side? If not, the inner work comes first (2.62-2.63).",
                "Am I ready to accept the outcome either way (2.38)? That readiness is what makes action clean."],
         reflection="In your own life, which duty are you avoiding because it is painful - and which of Krishna's five points speaks to that avoidance?"),
    dict(id="karma_yoga",
         patterns=[r"what is karma yoga", r"explain karma yoga", r"what does karma mean", r"what is karma\b"],
         primary="2.47", supporting=["3.9", "5.10"],
         understanding=("Karma Yoga is the Gita's path of action - the first great teaching "
                        "Krishna gives, and the one most of the book keeps returning to."),
         explanation=(
             "Karma means action; yoga here means disciplined union - a way of acting that "
             "frees instead of binds. Its heart is 2.47: your right is to your action, never "
             "to its fruits. Krishna is not teaching indifference to results in the sense of "
             "carelessness - 2.50 praises excellence in action itself. He is separating the "
             "two things we habitually fuse: the work, which is ours, and the outcome, which "
             "depends on a hundred factors beyond us. Act fully, offer the outcome, and the "
             "mind stays steady in success and failure alike (2.48) - that steadiness IS the "
             "yoga. Work done as an offering (yajna, 3.9), without clutching, leaves no bond "
             "of anxiety or ego behind (5.10)."),
         concepts=["karma yoga", "action without attachment to fruits", "equanimity (samatva)"],
         steps=["Before a task, name what is yours (effort, honesty, preparation) and what is not (others' response, final result).",
                "Work on the first list with full attention; formally release the second.",
                "Judge your day by the quality of action, not only by outcomes."],
         reflection="Which result are you clutching so tightly that it is spoiling the action itself?"),
    dict(id="gita_summary",
         patterns=[r"(summary|summarise|summarize|overview) of (the )?(whole )?(bhagavad )?gita",
                   r"summari[sz]e the (whole )?(bhagavad )?gita",
                   r"what is (the )?bhagavad gita about", r"what (does|do) (the )?gita teach",
                   r"main (teaching|message|idea) of (the )?gita"],
         primary="18.63", supporting=["2.7", "4.38"],
         understanding=("The Bhagavad Gita is an 18-chapter dialogue on the battlefield of "
                        "Kurukshetra: the warrior Arjuna, paralysed by grief and moral "
                        "confusion, turns to Krishna - his friend and charioteer - and asks "
                        "the question every thoughtful person eventually asks: what is the "
                        "right way to live and act?"),
         explanation=(
             "The teaching unfolds as a journey. Chapters 1-2: Arjuna's collapse, and the "
             "foundation - the self (atma) is eternal; act according to dharma without "
             "attachment to results (karma yoga). Chapters 3-5 deepen the path of action: "
             "work as offering, knowledge that frees, renunciation rightly understood. "
             "Chapter 6 turns inward - meditation and the mind as friend or enemy. "
             "Chapters 7-12 open the heart: devotion (bhakti), Krishna's divine nature, "
             "the cosmic vision of Chapter 11, and the portrait of the true devotee. "
             "Chapters 13-18 give clear knowledge: the field and its knower, the three "
             "gunas, faith, and finally surrender - ending with 18.63, where Krishna leaves "
             "the decision to Arjuna: 'Reflect fully, then act as you choose.' Three paths "
             "run through it all - action (karma), knowledge (jnana) and devotion (bhakti) - "
             "woven as one rope, not rival roads."),
         concepts=["karma yoga", "jnana - knowledge", "bhakti - devotion", "free and informed choice"],
         steps=["Study it in order once - the argument builds chapter by chapter (use Explore 18 Chapters).",
                "Then live with one verse at a time (Daily Wisdom), testing it in real situations.",
                "Ask questions as they arise - Arjuna's questions drive the whole book; yours can too."],
         reflection="Which of the three paths - action, knowledge, devotion - feels most like the road you are already on?"),
]
_CONCEPT_RES = [(c, [re.compile(p) for p in c["patterns"]]) for c in CONCEPTS]

def _concept_answer(question):
    q = question.lower()
    for c, pats in _CONCEPT_RES:
        if any(p.search(q) for p in pats):
            return {"question": question, "topic": None, "concept": c["id"],
                    "understanding": c["understanding"],
                    "primary": BY_REF[c["primary"]],
                    "supporting": [BY_REF[r] for r in c["supporting"]],
                    "explanation": c["explanation"], "concepts": c["concepts"],
                    "steps": c["steps"], "reflection": c["reflection"], "deep": True}
    return None


# -------------------------------------- direct verse lookup (v5) --------
_REF_PATTERNS = [
    re.compile(r"chapter\s*(\d{1,2})\s*(?:verse|v\.?)\s*(\d{1,2})"),
    re.compile(r"(?:verse|sloka|shloka)\s*(\d{1,2})[.\s](\d{1,2})"),
    re.compile(r"^\s*(?:explain|meaning of|tell me)?\s*(\d{1,2})\.(\d{1,2})\s*[?.!]?\s*$"),
]

def _direct_verse_answer(question):
    q = question.lower()
    for pat in _REF_PATTERNS:
        m = pat.search(q)
        if m:
            ref = f"{int(m.group(1))}.{int(m.group(2))}"
            v = BY_REF.get(ref)
            if v:
                rel = [x for x in get_index().search(question + " " + v["translation"], top=4)
                       if x["ref"] != ref][:2]
                return {"question": question, "topic": None, "direct_ref": ref,
                        "understanding": (f"You asked about Chapter {v['chapter']}, Verse "
                                          f"{v['verse']} directly - here it is in full, exactly "
                                          "as it stands in the Gita, with its meaning layered "
                                          "below."),
                        "primary": v, "supporting": rel,
                        "explanation": explain_verse(v),
                        "concepts": ["direct verse study"],
                        "steps": ["Read the Sanskrit and transliteration aloud once - the sound is part of the study.",
                                  "Read the word-by-word meanings, then the translation again.",
                                  "Note one line that speaks to your life today, and why."],
                        "reflection": "What does this verse ask of you - not in general, but this week?",
                        "deep": True}
    return None

# ------------------------------------------------------------- answers ----
# A short, vague cry for help carries no topic words of its own ("I feel
# lost"). When the caller supplies the user's dominant theme from their
# personal memory, the answer may lean on that theme - transparently,
# via a personal_note in the result. Guards (crisis / out-of-scope /
# concept / direct verse) always run BEFORE this is consulted.
_VAGUE_RE = re.compile(
    r"\bi (feel|am feeling)\b|\bfeeling (lost|low|empty|stressed|anxious|sad|tired|"
    r"confused|restless|down|alone)\b|\bi am (lost|stressed|confused|restless|"
    r"anxious|sad|tired|worried|scared)\b|\bhelp me\b|\bguide me\b|\bno peace\b|"
    r"\bmind is not (at peace|calm)\b|\bnothing is working\b", re.I)
_TOPIC_BY_ID = {t["id"]: t for t in TOPICS}


def answer(question, deep=False, hint_topic_id=None):
    """Build a scripture-grounded answer. Layer order (v5): crisis safety ->
    respect guard -> concept questions about the Gita itself -> out-of-scope
    patterns -> topic/retrieval with a confidence gate that abstains rather
    than forcing an unrelated verse."""
    q = question.lower()
    if any(p.search(q) for p in _CRISIS_RE):
        return _crisis_answer(question)
    if any(p.search(question.lower()) for p in _RESPECT_RE):
        return _respect_answer(question)
    concept = _concept_answer(question)
    if concept:
        return concept
    direct = _direct_verse_answer(question)
    if direct:
        return direct
    if any(p.search(q) for p in _OOS_RE):
        return _abstain_answer(question)
    topic = detect_topic(question)
    hint = None
    if topic is None and hint_topic_id and _VAGUE_RE.search(q):
        hint = _TOPIC_BY_ID.get(hint_topic_id)
    if topic is None and hint is None:
        idx = get_index()
        tf = idx.tfidf_scores(question)
        tf_max = max(tf) if tf else 0.0
        sem = get_semantic().scores(question) if get_semantic() else None
        sem_max = float(max(sem)) if sem is not None else None
        if tf_max < 0.06 and (sem_max is None or sem_max < 0.30):
            return _abstain_answer(question, reason="low-confidence")
    results = get_index().search(question, topic=topic or hint, top=5 if deep else 3)
    primary, supporting = results[0], results[1:]
    note = explain_verse(primary) or \
        "Read through its translation slowly. This verse was retrieved because its teaching speaks most directly to the situation in your question - consider how its central idea applies before moving to the supporting verses."
    result = {
        "question": question,
        "topic": topic,
        "understanding": topic["understanding"] if topic else
            "Let us look at your situation through the Bhagavad Gita's teaching, starting with the verse that speaks to it most directly.",
        "primary": primary, "supporting": supporting,
        "explanation": note,
        "concepts": topic["concepts"] if topic else [],
        "steps": topic["steps"] if topic else [
            "Read the primary verse and its translation once more, slowly.",
            "Note which line speaks to your situation most directly, and why.",
            "Choose one small action today that this teaching suggests.",
            "Return and ask a follow-up - understanding deepens in dialogue, as it did for Arjuna."],
        "reflection": topic["reflection"] if topic else
            "What part of this teaching feels most relevant to your situation - and what would change if you acted on it?",
        "deep": deep,
    }
    if hint is not None:
        result["personal_note"] = (
            "From your own earlier questions, GITA remembers that your "
            f"concerns often return to {hint['label']}. This answer leans "
            "on that teaching; if you meant something else, ask in a few "
            "more words and GITA will answer that directly.")
    return result

def to_markdown(a):
    if a.get("abstain") or not a.get("primary"):
        return ("### Understanding your question\n" + a["understanding"] +
                "\n\n### You could ask\n" + "\n".join(f"- {x}" for x in a["steps"]) +
                f"\n\n### Reflection\n*{a['reflection']}*")
    p = a["primary"]
    ch = CHAPTER_BY_NUM[p["chapter"]]
    head = ""
    if a.get("crisis"):
        head = "### Please read this first\n" + a["understanding"] + "\n\n"
        lines = [head.rstrip(),
                 f"### A teaching for later - Chapter {p['chapter']}, Verse {p['verse']} ({ch['name']})\n",
                 f"**Sanskrit:** {p['sanskrit']}\n",
                 f"**Transliteration:** {p['transliteration']}\n",
                 f"**Translation (Swami Sivananda):** {p['translation']}",
                 f"### Explanation\n{a['explanation']}",
                 "### What to do now\n" + "\n".join(f"- {x}" for x in a["steps"])]
        if a["supporting"]:
            lines.append("### Supporting verses\n" + "\n".join(
                f"- **{v['ref']}** - {v['translation']}" for v in a["supporting"]))
        lines.append(f"### Reflection\n*{a['reflection']}*")
        return "\n\n".join(lines)
    lines = [
        f"### Understanding your situation\n{a['understanding']}",
        f"### Relevant teaching — Chapter {p['chapter']}, Verse {p['verse']} ({ch['name']})\n",
        f"**Sanskrit:** {p['sanskrit']}\n",
        f"**Transliteration:** {p['transliteration']}\n",
        f"**Translation (Swami Sivananda):** {p['translation']}",
        f"### Explanation\n{a['explanation']}",
        "### Practical application\n" + "\n".join(f"- {x}" for x in a["steps"]),
    ]
    if a["supporting"]:
        lines.append("### Supporting verses\n" + "\n".join(
            f"- **{v['ref']}** — {v['translation']}" for v in a["supporting"]))
    if a.get("personal_note"):
        lines.append(f"### From your earlier questions\n{a['personal_note']}")
    lines.append(f"### Reflection\n*{a['reflection']}*")
    return "\n\n".join(lines)

FOLLOWUP_PHRASES = ["explain more", "explain that", "in detail", "simple words",
                    "simpler", "give an example", "that verse", "this verse",
                    "tell me more", "go deeper", "what does it mean",
                    "explain it", "explain this verse", "and why", "why so"]

def answer_with_context(question, context=None, deep=False, hint_topic_id=None):
    """Follow-up aware answer: 'explain that verse in simple words' reuses
    the previous verse as primary instead of starting a new search."""
    q = question.lower()
    if (any(p.search(q) for p in _CRISIS_RE) or any(p.search(q) for p in _OOS_RE)
            or _direct_verse_answer(question)):
        return answer(question, deep=deep, hint_topic_id=hint_topic_id)
    if context and any(p in q for p in FOLLOWUP_PHRASES):
        primary = BY_REF.get(context.get("primary_ref", ""), None)
        if primary:
            topic = context.get("topic")
            topic_obj = next((t for t in TOPICS if t["label"] == topic), None)
            supporting = [BY_REF[r] for r in (topic_obj["key_refs"] if topic_obj else [])
                          if r != primary["ref"] and r in BY_REF][:2]
            if not supporting:
                supporting = get_index().search(context.get("question", question),
                                                topic=topic_obj, top=3)
                supporting = [v for v in supporting if v["ref"] != primary["ref"]][:2]
            simple = ("in simple" in q or "simpler" in q or "simple words" in q)
            note = explain_verse(primary)
            expl = (("In very simple words: " + note) if simple and note else
                    "Going deeper: " + note + " Notice how the verse is built - Krishna first "
                    "names the inner state, then its cause, then the way out. Read the translation "
                    "once more and mark the exact line that answers your situation; in the original "
                    "dialogue Arjuna does exactly this, asking one question at a time until the "
                    "teaching becomes his own understanding.")
            return {"question": question, "topic": topic_obj,
                    "understanding": "Continuing with the same teaching, as Arjuna continued with Krishna - one verse, understood deeply, is worth more than ten read quickly.",
                    "primary": primary, "supporting": supporting, "explanation": expl,
                    "concepts": topic_obj["concepts"] if topic_obj else [],
                    "steps": topic_obj["steps"] if topic_obj else [],
                    "reflection": topic_obj["reflection"] if topic_obj else
                        "What is one line of this verse you will carry into today?",
                    "deep": True, "followup": True}
    return answer(question, deep=deep, hint_topic_id=hint_topic_id)

def validate_answer(a):
    """Citation validation (blueprint Module: Response Validation).
    Returns (ok, issues): every cited verse must exist in the dataset and
    its Sanskrit must match the dataset character-for-character."""
    issues = []
    if a.get("abstain") or not a.get("primary"):
        return True, issues
    for v in [a["primary"]] + a.get("supporting", []):
        src = BY_REF.get(v["ref"])
        if src is None:
            issues.append(f"{v['ref']}: not in dataset")
        elif src["sanskrit"] != v["sanskrit"]:
            issues.append(f"{v['ref']}: Sanskrit mismatch")
        elif src["chapter"] != v["chapter"] or src["verse"] != v["verse"]:
            issues.append(f"{v['ref']}: chapter/verse mismatch")
    return (not issues), issues

def search_verses(keyword, limit=25):
    """Direct verse search: by reference ('2.47'), Sanskrit/transliteration
    fragment, or any word in the English/Hindi translation."""
    k = keyword.strip().lower()
    if not k:
        return []
    if k in BY_REF:
        return [BY_REF[k]]
    out = []
    for v in VERSES:
        if (k in v["translation"].lower() or k in v["transliteration"].lower()
                or k in v["sanskrit"] or k in v.get("translation_hi", "")):
            out.append(v)
        if len(out) >= limit:
            break
    return out

# ---------------------------------------------------------------- quiz ----
# UI strings for the app (v4+: the app presents in English - Sanskrit,
# transliteration and the Sivananda English translation for every verse).
STRINGS = {
    "en": {
        "understanding": "Understanding your situation",
        "teaching": "Relevant teaching",
        "explanation": "Explanation",
        "practical": "Practical application",
        "supporting": "Supporting verses",
        "reflection": "Reflection",
        "validated": "Citations verified against the dataset",
    },
}

# The Gita's most important / most quoted verses. The app's welcome card
# shows one of these at random, with its meaning. Every reference is
# validated against the knowledge base (see scripts/verify_dataset.py
# expectations and test_engine.py).
IMPORTANT_VERSES = [
    "2.14",   # endure pleasure and pain, they come and go
    "2.20",   # the soul is unborn, eternal, never dies
    "2.47",   # your right is to action alone, never to its fruits
    "2.70",   # peace, like the ocean filled yet still
    "3.21",   # whatever a great person does, others follow
    "4.7",    # whenever dharma declines, I manifest Myself
    "4.8",    # to protect the good and restore dharma, age after age
    "5.18",   # the wise see all beings with an equal eye
    "6.5",    # the mind can be your best friend or your worst enemy
    "9.22",   # I personally carry what My devotees lack
    "9.27",   # whatever you do, offer it to Me
    "10.20",  # I am the Self seated in the hearts of all beings
    "12.13",  # one who hates no being is very dear to Me
    "15.15",  # I am seated in the hearts of all
    "18.63",  # reflect fully, then act as you choose - free will
    "18.65",  # fix your mind on Me and you shall reach Me
    "18.66",  # surrender unto Me alone; do not grieve
    "18.78",  # where Krishna and Arjuna are, there is victory
]


def daily_verse(on=None):
    on = on or datetime.date.today()
    day_index = on.toordinal()
    keys = [r for r in KEY_VERSE_NOTES if r in BY_REF]
    ref = keys[day_index % len(keys)]
    v = BY_REF[ref]
    topic = next((t for t in TOPICS if ref in t["key_refs"]), None)
    return {"verse": v, "note": explain_verse(ref),
            "lesson": (topic["steps"][day_index % len(topic["steps"])] if topic
                       else "Read this verse once in the morning and once at night today."),
            "reflection": (topic["reflection"] if topic else
                           "What is this verse asking you to notice today?")}

# ------------------------------------------------- optional LLM polish ----
def polish_with_llm(markdown, question, api_key, provider="gemini"):
    """Rewrite the grounded answer more conversationally using an LLM that
    receives ONLY the retrieved verses. Returns None on any failure OR if
    the polished text cites a verse that was not in the grounded answer -
    the caller then keeps the grounded answer. The API key travels in a
    header, never in the URL."""
    import urllib.request
    prompt = ("You are GITA, an educational companion for the Bhagavad Gita. "
              "Rewrite the answer below to be warmer and clearer for this question. "
              "STRICT RULES: use only the verses and references already in the answer; "
              "do not add, change or invent any Sanskrit verse, chapter or verse number; "
              "keep the sections; do not claim to be Krishna; be respectful to every "
              "faith, person and community - never disparage anyone, never claim any "
              "religion is superior or inferior.\n\n"
              f"Question: {question}\n\nAnswer:\n{markdown}")
    try:
        if provider == "gemini":
            url = ("https://generativelanguage.googleapis.com/v1beta/models/"
                   "gemini-2.0-flash:generateContent")
            body = {"contents": [{"parts": [{"text": prompt}]}]}
            req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json",
                                                  "x-goog-api-key": api_key})
            out = json.loads(urllib.request.urlopen(req, timeout=40).read())
            text = out["candidates"][0]["content"]["parts"][0]["text"]
        else:  # openai
            body = {"model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": prompt}]}
            req = urllib.request.Request("https://api.openai.com/v1/chat/completions",
                                         data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json",
                                                  "Authorization": f"Bearer {api_key}"})
            out = json.loads(urllib.request.urlopen(req, timeout=40).read())
            text = out["choices"][0]["message"]["content"]
    except Exception:
        return None
    text = (text or "").strip()
    if len(text) <= 100:
        return None
    # Citation guard: any real verse reference in the polish that was NOT in
    # the grounded answer means the LLM drifted - reject the polish.
    allowed = set(re.findall(r"\b(\d{1,2}\.\d{1,2})\b", markdown))
    cited = set(re.findall(r"\b(\d{1,2}\.\d{1,2})\b", text))
    if {r for r in cited - allowed if r in BY_REF}:
        return None
    return text

if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "I am studying hard but I am scared of failing my exam"
    print(to_markdown(answer(q)))
