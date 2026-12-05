# 60-second demo video: recording script

The README's GIF ([docs/media/demo.gif](media/demo.gif)) follows the same steps without narration; it was made with
`scripts/record_demo_gif.py`. This script is for a narrated video recorded by hand.

What the video shows: the assistant stores facts, recalls them in a new chat, replaces a fact that changed, and forgets
on request. Then one measured result. Record the live demo: https://memory-assistant-demo.onrender.com

## Before recording

- Open the demo once, about a minute before you record. On the free plan the first visit after a quiet spell takes
  about a minute while the demo wakes up.
- Click **Forget me** so the list starts empty.
- Zoom the browser to 125% so the text is readable in a small player. Close other tabs and notifications.
- Recorder: Windows **Win + Alt + R** (Xbox Game Bar) records the current window. **Snipping Tool**'s Record mode
  records a chosen area, which crops out the taskbar.
- Type the messages exactly as written below. The demo picks out facts with simple rules, so other phrasings may
  not be understood (for example, "Pune has been home for years" is not).

## Shots and narration (about 60 seconds)

| Time | On screen | Say (or show as a caption) |
|---|---|---|
| 0:00-0:06 | The demo page, the top banner visible | "Memory Assistant gives a chatbot long-term memory for each user, kept in Qdrant." |
| 0:06-0:16 | Type **I live in Pune**, press **Send**. Point to *Stored or replaced by it: User lives in Pune* | "I tell it a fact. It pulls out a short memory and stores it." |
| 0:16-0:24 | Type **I work as a teacher**, Send | "Each fact is stored on its own." |
| 0:24-0:34 | Reload the page (a new chat). Type **Where do I live?**, Send. Point to *Recalled for it: User lives in Pune* | "In a new chat, it finds the right memory by meaning and by keywords." |
| 0:34-0:44 | Type **I live in Delhi**, Send. Scroll to *Everything remembered about you*: Delhi, not Pune | "When a fact changes, it replaces the old one instead of keeping both." |
| 0:44-0:50 | Click **Forget me**. The list empties | "And it forgets everything about a user on request." |
| 0:50-1:00 | Cut to the README results table (hybrid search) | "Hybrid search lifted retrieval on LongMemEval from 0.613 to 0.716, measured on 419 questions. Code, tests and every number are on GitHub." |

## Notes

- The replies are an offline echo, not a language model. Say so if anyone asks: the demo shows the memory, not a
  chatbot's answers, and it needs no API key.
- Only quote numbers from the README. The one in the last shot is LongMemEval-S, turn-level all@5, dense 0.613 ->
  hybrid 0.716, one run.
- Keep the raw recording. Trim the start and end in the Windows Photos video editor or Clipchamp, and export at 1080p.
