# Post

On 20 January 2025, one hour of electricity in Germany cost €583 per MWh. My forecast had said €221.

That bothered me. In my last project, ready-made AI models beat the standard forecast, but they still missed hours like this one. So I asked a smaller question: can we at least know the day before that something extreme is likely?

I tried a lot. Trained detectors, the maths of rare events, separate rules for extreme hours, warnings when two models disagree. I wrote down the rules first and then tested on 2026.

Not one of these ideas clearly beat its simple alternative. Mostly that meant taking a good price forecast and looking at how close it gets to the limit.

What did help was knowing tomorrow's wind and sun in time. The official forecast comes out after the auction, so in real life it is too late. With weather forecasts that were already there before the auction, the score for finding high prices rose from 0.40 to 0.62 (1 is perfect).

With that data, my alarm caught 50 of the 52 high-price days of 2026. It also cried wolf: on 59 other days it warned and no high price came.

And the €583 hour? I compared 37 ways to raise an alarm. One would have caught it, and only just.

If you work with power prices: what do you look at the day before a spike?

# Notes for posting

- Attach `carousel.pdf` as a document (6 pages). To post single images instead, use pages 1, 5 and 6.
- Data credit is on every page: Bundesnetzagentur, SMARD.de and Open-Meteo.
- 2026 was not used to choose the models, but its forecast errors were already known from the first project. If someone asks, say so.
- Nothing has been posted.
