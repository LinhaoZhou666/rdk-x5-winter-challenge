# XiaoChu — Development Process and Design Decisions

**Robotics Dream Keeper Challenge — Winter 2026 | Stage 2 to Stage 3 | Linhao Zhou**

## 1. Rethinking Automatic Weighing

In my Stage 2 proposal, I wanted XiaoChu to read the weight on a kitchen scale in real time and tell the user when to slow down or stop adding a seasoning.

I explored two approaches to this feature. First, I investigated using a Bluetooth kitchen scale to obtain weight readings directly. During compatibility work and testing, I found that integrating different devices was challenging and that the additional data handling could affect the responsiveness of other functions. If the weight feedback arrived too late, even an accurate reading would not be particularly useful to the cook.

I then tried using the camera to read the display of an ordinary digital kitchen scale. I experimented with camera positioning, image cropping, perspective correction and digit recognition.

After repeated adjustments, I found that this approach depended heavily on the camera angle, lighting conditions and visibility of the display. Even when the digits could be recognised, it was difficult to guarantee timely and stable feedback while the user was continuously pouring a seasoning.

I spent considerable time developing and testing this feature. As I worked on it, however, I began to realise that if a feature intended to make cooking easier actually created more work for the user, it was moving away from my original goal.

I therefore decided not to include automatic weighing in the final Stage 3 prototype. Instead, the user provides the ingredient weight directly, and XiaoChu calculates the corresponding recipe quantities.

## 2. From Weight Recognition to Seasoning Recognition

When reconsidering the use of the vision system, I returned to the needs of the people I wanted to help.

XiaoChu is intended not only for Chinese cooking beginners, but also for people who want to try Chinese cuisine and are unfamiliar with the Chinese language and ingredients. Even after purchasing Chinese seasonings, they may not know the differences between the products or understand how to use them.

Rather than using the camera to read a scale, I felt that helping people identify seasonings and understand their uses would address a more immediate need.

I therefore shifted the focus of the vision system to seasoning recognition, using the RDK X5's BPU for OCR inference, a local seasoning vocabulary and multi-frame confirmation. XiaoChu can identify supported seasoning labels and explain their uses in both Chinese and English.

## 3. From External AI to a Combination of Local Recipes and AI Consultation

Early in the development of the cooking guidance system, I tried using the DeepSeek API to generate recipes, ingredient quantities and cooking instructions dynamically, and to deliver the returned information through XiaoChu's voice system.

After several days of testing and iteration, I found that relying entirely on an external language model made it difficult to manage the complete cooking workflow and its context consistently.

For example, during testing, the system sometimes asked the user to confirm that preparation was complete, even though the ingredients were already in the pan and cooking had begun. This was not practical in a real kitchen.

I therefore redesigned the guidance system to combine a deterministic cooking workflow with language model assistance. The final prototype contains 30 structured Chinese recipes. The local program calculates the ingredient proportions, manages the cooking steps and provides bilingual guidance, making the cooking workflow more stable and controllable.

For dishes outside the built-in recipe library, XiaoChu can still consult an external AI service for ingredient quantities and cooking instructions. This allows the system to retain flexibility while providing a more reliable experience for the built-in recipes.

## 4. Reflection

From the initial Stage 2 proposal to the Stage 3 prototype, XiaoChu went through several technical experiments and design changes.

For me, developing this project was not only about implementing the features I had originally planned, but also about testing those ideas and reconsidering what users actually need.

My goal was not to build a robot with as many features as possible, but to develop an intelligent cooking assistant that genuinely makes Chinese cooking more accessible and helps people solve practical problems.
