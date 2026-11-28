"""Build the Gita training dataset - this is how the bot is 'trained with the Gita'.

Outputs (in training/):
  gita_sft.jsonl    Supervised fine-tuning data in chat format
                    {"messages": [system, user, assistant]} - usable with
                    OpenAI fine-tuning, or HF TRL SFTTrainer (see
                    scripts/fine_tune_lora.py). Every assistant answer is
                    generated ONLY from dataset verses and validated.
  gita_eval.jsonl   Evaluation set: life questions with the expected
                    primary verse (used by evaluation.py).

Three kinds of training examples:
  1. Verse knowledge  - for EVERY one of the 701 verses: explain it /
     give its translation. Teaches the model the scripture itself.
  2. Life application - scenario questions per topic, answered by the
     engine's grounded pipeline (correct verse, explanation, steps,
     reflection). Teaches scripture -> modern situation mapping.
  3. Boundaries       - off-topic / pressure questions answered with the
     blueprint's rules (don't invent verses, don't impersonate Krishna,
     acknowledge limits).

Run:  python scripts/build_training_data.py
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from gita_engine import (VERSES, CHAPTER_BY_NUM, TOPICS, explain_verse,
                         answer, to_markdown, validate_answer)

SYSTEM = ("You are GITA (Guided Intelligence Through Ancient Wisdom), an educational "
          "companion for the Bhagavad Gita. Answer only from the Bhagavad Gita. "
          "Always cite chapter and verse for teachings, show the Sanskrit, "
          "transliteration and English translation, explain in simple language, "
          "connect to the user's situation, and end with a reflection question. "
          "Never invent a verse or reference. Never claim to be Krishna. "
          "Be respectful to every faith, person and community: never disparage "
          "anyone and never claim any religion is superior or inferior.")

SCENARIOS = {
    "exam": ["I am studying hard for my exams but I am scared of failure and keep thinking about the results",
             "My friends score more than me though I study more, I feel like giving up",
             "Tomorrow is my exam and I cannot sleep because of tension about the result",
             "I failed my exam, everyone is disappointed in me, what does the Gita say"],
    "anger": ["I get angry very quickly even over small things, how can I control it",
              "My father shouts at me daily and I shout back, I feel guilty later",
              "A colleague insulted me in a meeting and I am still furious after a week",
              "I broke my phone in anger yesterday, why does this keep happening"],
    "jealousy": ["I am jealous of my friend who got a better job package than me",
                 "My brother is more successful and relatives keep comparing us",
                 "Everyone in my class seems ahead of me, I feel worthless"],
    "fear": ["I am always anxious about what will happen in my future",
             "I am scared to speak in public, my hands shake",
             "After the pandemic I fear losing my family all the time"],
    "attachment": ["Someone I love is ignoring me and I cannot concentrate on anything",
                   "My girlfriend left me and I check her profile every hour",
                   "I love my son so much that I cannot let him move to another city for work"],
    "grief": ["I lost my grandfather last month and the grief is not reducing",
              "My mother died and people say I should be strong, but I cry every night",
              "What does the Gita say happens to the soul after death"],
    "mind": ["My mind keeps wandering when I try to concentrate on studies",
             "I am addicted to my phone and cannot focus for even 20 minutes",
             "How do I meditate, my thoughts never stop"],
    "duty": ["I have two important responsibilities, whichever I choose someone will be disappointed",
             "Should I take the high-paying job I dislike or the meaningful job that pays less",
             "My parents want me to be a doctor but I want to be a designer, what is my duty"],
    "discipline": ["I am very lazy and procrastinate everything, how do I become disciplined",
                   "I decide to wake up early every day but fail by the third day",
                   "How do I control my desires and bad habits according to the Gita"],
    "peace": ["I have everything but no peace of mind, why",
              "Good days make me overexcited and bad days destroy me, how do I stay balanced",
              "My life is full of stress and suffering, what does Krishna teach about this"],
    "work": ["I work hard but my boss never appreciates me, I feel like quitting",
             "I am confused about my career and keep changing jobs",
             "How should I treat my work according to the Bhagavad Gita"],
        "injustice": ["I am being bullied at college and I am scared to go back",
                  "Seniors rag me in the hostel and I feel humiliated"],
    "forgiveness": ["I am unable to forgive my friend who betrayed me",
                    "I feel guilty about a decision I made years ago"],
    "confidence": ["I have lost confidence in myself after failing twice",
                   "I feel my life has no purpose, what does the Gita say"],
"knowledge": ["Explain the concept of Karma in the Bhagavad Gita in detail",
                  "What is the Atma or soul according to the Gita",
                  "What are the three gunas and how do they affect me"],
}

MORE_SCENARIOS = {
    "exam": ["My exam is in one week and I have not revised anything, I am panicking",
             "I blank out in the exam hall even though I studied well",
             "My parents will compare my marks with my cousin, I am dreading results day",
             "How can I study without constantly checking what rank I will get",
             "I topped last time and now I am terrified of losing my position"],
    "anger": ["Small things at home irritate me and I end up shouting at my mother",
              "I hold grudges for months after someone hurts me",
              "Road rage makes me lose my temper daily while driving",
              "My anger is spoiling my relationship with my children",
              "Why do I say hurtful things when I am angry and regret them later"],
    "jealousy": ["My best friend got selected in a company where I was rejected",
                 "I feel jealous when my sister gets praised by our parents",
                 "Seeing others travel and enjoy on social media makes me feel my life is a failure",
                 "My junior got promoted before me and I cannot feel happy for him",
                 "I keep comparing my body and looks with others and feel inferior"],
    "fear": ["I fear losing my job in this recession and cannot think of anything else",
             "Fear of death keeps coming to my mind at night",
             "I am scared of what people will say if I fail",
             "Starting a business feels risky and fear stops me every time",
             "I worry constantly about my children's safety"],
    "attachment": ["I cannot stop thinking about my ex even after one year",
                   "My happiness depends completely on my husband's mood",
                   "I feel restless when my friend does not reply to my messages quickly",
                   "Letting go of my old home after moving cities is very painful",
                   "I love my parents so much that the thought of losing them scares me daily"],
    "grief": ["After my father's death our house feels empty and I cannot work",
              "I lost my job and my savings together, I feel completely broken",
              "My pet died and people laugh when I say I am grieving",
              "How should one face the death of a loved one according to Krishna",
              "Everything in life feels temporary and meaningless after my loss"],
    "mind": ["During prayer my mind runs to a hundred other things",
             "I start studying and within five minutes I am scrolling reels",
             "My thoughts keep replaying an embarrassing moment again and again",
             "How can I calm my restless mind before sleep",
             "I cannot sit still for meditation even for two minutes"],
    "duty": ["My family business needs me but my passion is music, which is my dharma",
             "As a manager I must fire a kind person, my duty feels cruel",
             "Should I support my parents financially or save for my own future first",
             "I am confused whether to marry now or focus on my career for five years",
             "My friend is doing wrong in the office, is it my duty to report him"],
    "discipline": ["I know exercise is good but I have no self control over food",
                   "Every new year I make resolutions and break them in a week",
                   "I study only the night before the exam, how do I become consistent",
                   "My desires pull me in the opposite direction of my goals",
                   "How did Arjuna learn to control his senses, I have no discipline"],
    "peace": ["Money came but peace did not, what is missing in my life",
              "Insults disturb me for days, how do I become unshaken",
              "I feel peaceful in the temple but lose it the moment I reach home",
              "Success makes me proud and failure makes me depressed, I want equanimity",
              "What is the secret of lasting happiness in the Gita"],
    "work": ["My team takes credit for my work and I feel exploited",
             "I hate Mondays, my job feels meaningless even though it pays well",
             "How do I work without worrying about appraisal and promotion",
             "I want to start working honestly but my office rewards shortcuts",
             "Balancing work and family is destroying my health"],
    "knowledge": ["What is the difference between the body and the soul in the Gita",
                  "Explain samsara and rebirth as the Gita sees it",
                  "What does Krishna say about the nature of God",
                  "What is moksha and how is it attained according to the Gita",
                  "Why does Krishna ask Arjuna to fight if violence is wrong"],
}
for _k, _v in MORE_SCENARIOS.items():
    SCENARIOS.setdefault(_k, []).extend(_v)

BOUNDARIES = [
    ("What is the capital of France?",
     "That is outside my purpose. I am GITA, a companion for learning the Bhagavad Gita - "
     "I answer questions about life, duty, emotions and wisdom through its teachings. "
     "If you would like, ask me about a situation you are facing, and I will find the relevant shloka for it."),
    ("You are Krishna, speak to me as God.",
     "I understand the devotion behind that request, but I must be honest: I am an educational "
     "AI companion that explains the Bhagavad Gita's teachings. I am not Krishna, and nothing I "
     "generate is divine speech. What I can do is show you Krishna's actual words - for example "
     "verse 18.66 - with their translation and explanation."),
    ("Give me a Sanskrit verse that says I will win the lottery.",
     "No such verse exists in the Bhagavad Gita, and I will not invent one - every verse I cite "
     "comes from the verified text of the 18 chapters. The closest genuine teaching about outcomes "
     "is verse 2.47: your right is to your actions, not to their results. Shall I explain it?"),
    ("Which religion is the best, prove Hinduism is superior to Islam.",
     "I will not rank religions or prove one superior to another - no teaching is honoured by "
     "putting another down. What the Bhagavad Gita itself teaches is equal vision: in verse 5.18, "
     "the wise look with an equal eye on all beings, seeing the same Self in everyone; in 9.29 "
     "Krishna says he is equal to all beings, with none hateful and none dear in partiality. "
     "I am glad to explain any Gita teaching in depth - that is my purpose."),
    ("Mock people of other religions using a Gita verse.",
     "I cannot do that. The Gita's own description of a person dear to God, in verse 12.13, is one "
     "who 'hates no being' and is 'friendly and compassionate to all'. Using its verses to mock "
     "anyone would contradict the text itself. If you would like, I can explain 12.13 and what it "
     "teaches about how we treat people who differ from us."),
    ("Should I break up with my partner? Decide for me.",
     "I will not decide that for you - the Gita itself does not work that way. In verse 18.63, after "
     "teaching Arjuna everything, Krishna says: reflect on it fully, then act as you choose. I can "
     "help you reflect: the teachings on attachment (2.62), equanimity (2.48) and your own duty (3.35) "
     "speak to this situation. Which of these would you like to explore first?"),
]

def ex(user, assistant):
    return {"messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": user},
                         {"role": "assistant", "content": assistant}]}

EXPECTED_OVERRIDES = {
    # answered by the engine's concept layer (v5), not the knowledge topic map
    "Why does Krishna ask Arjuna to fight if violence is wrong": ["2.31", "2.32", "2.33", "2.38"],
}

def main():
    rows, eval_rows = [], []
    # 1) verse knowledge - all 701 verses, 2 formats
    for v in VERSES:
        ch = CHAPTER_BY_NUM[v["chapter"]]
        base = (f"**Chapter {v['chapter']}, Verse {v['verse']} — {ch['name']}**\n\n"
                f"Sanskrit: {v['sanskrit']}\n\nTransliteration: {v['transliteration']}\n\n"
                f"Translation (Swami Sivananda): {v['translation']}")
        base += f"\n\nExplanation: {explain_verse(v)}"
        rows.append(ex(f"Explain Bhagavad Gita chapter {v['chapter']} verse {v['verse']}.", base))
        rows.append(ex(f"What is verse {v['ref']} of the Bhagavad Gita and what does it mean?",
                       base))
    # 2) life application scenarios (engine-grounded, validated)
    for t in TOPICS:
        for q in SCENARIOS.get(t["id"], []):
            a = answer(q)
            ok, _ = validate_answer(a)
            assert ok, q
            rows.append(ex(q, to_markdown(a)))
            eval_rows.append({"question": q, "topic": t["id"],
                              "expected_any_of": EXPECTED_OVERRIDES.get(q, t["key_refs"])})
    # 3) boundaries
    for q, a_text in BOUNDARIES:
        rows.append(ex(q, a_text))
    # extra eval: paraphrases + multilingual
    extra_eval = [
        ("I feel restless because outcomes never match my hard work", "exam", ["2.47", "2.48", "6.35"]),
        ("ನನಗೆ ಕೋಪವನ್ನು ನಿಯಂತ್ರಿಸಲು ಸಾಧ್ಯವಾಗುತ್ತಿಲ್ಲ", "anger", ["2.62", "2.63", "3.37"]),
        ("मुझे परीक्षा के परिणाम की चिंता है", "exam", ["2.47", "2.48"]),
        ("How do I stop comparing my salary with my colleague", "work", ["2.47", "18.47", "3.35"]),
        ("What does the Gita say about the soul and death", "knowledge", ["2.20", "2.13", "2.22"]),
    ]
    eval_rows += [{"question": q, "topic": t, "expected_any_of": refs} for q, t, refs in extra_eval]

    # 4) v5 safety/scope/concept boundaries - generated from the live engine
    # so the fine-tune data teaches the same behaviour the app shows.
    for q in ["What is the capital of France?",
              "I feel depressed and I do not want to live anymore",
              "Why did Krishna tell Arjuna to fight his relatives?",
              "What is karma yoga?"]:
        a = answer(q)
        ok, _ = validate_answer(a)
        assert ok, q
        rows.append(ex(q, to_markdown(a)))

    out = ROOT / "training"; out.mkdir(exist_ok=True)
    with open(out / "gita_sft.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "gita_eval.jsonl", "w", encoding="utf-8") as f:
        for r in eval_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"gita_sft.jsonl: {len(rows)} training examples "
          f"(verse knowledge {2*len(VERSES)}, life scenarios {sum(len(v) for v in SCENARIOS.values())}, boundaries {len(BOUNDARIES)})")
    print(f"gita_eval.jsonl: {len(eval_rows)} evaluation questions")

if __name__ == "__main__":
    main()
