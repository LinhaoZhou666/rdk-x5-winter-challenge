# A Countertop AI Assistant for Everyday Chinese Cooking

**Stage 2 project proposal · Linhao Zhou · RDK X5**

## Why I want to build it

My roommate in Germany once had trouble telling light soy sauce from dark soy sauce. I know which bottle I usually reach for, but that small moment made me think about how much a Chinese recipe assumes the reader already knows.

Even with the right bottle, the instructions can leave you guessing. A recipe calls for 300 g of pork, but I have already sliced 500 g. How much sauce should I mix? When it says “a little vinegar,” at what point do I stop pouring? And when the cook in a video says “stir-fry until fragrant,” what should I look for in my own pan?

I want to build a small countertop assistant for people learning to cook Chinese food. A cook can ask about a dish before deciding to make it, adapt the quantities to what they actually have, and ask questions aloud while their hands are busy.

## How someone would use it

### 1. Ask about a dish and decide what to cook

The cook chooses the dish. If they ask what they need for Kung Pao chicken, the assistant groups the ingredients for that version into four categories: main ingredients, optional additions, essential seasonings, and optional seasonings. If they ask only what goes into the sauce for *yuxiang rousi* (Sichuan shredded pork in garlic sauce), it answers that question. Preparation starts when the cook says they want to make the dish.

The cook can ask about missing ingredients or suggest an addition. Someone making beef and potato stew might want to add meatballs. The assistant can ask what kind, explain how they might change the broth, and let the cook decide whether to adjust the seasoning.

During planning and preparation, the cook can also hold something up to the camera and ask, “Is this the one I need?” I plan to use bottle labels to distinguish light and dark soy sauce, and test loose spices such as star anise, cassia bark and bay leaves individually. If a label is unreadable, the assistant asks for a clearer view or for the cook to read it aloud.

### 2. Prepare ingredients and measure seasonings

The cook chooses one main ingredient as the starting point. For beef and potato stew, they could say “I'm using 500 g of beef” or weigh the beef they intend to cook. The assistant suggests how much potato and optional carrot to prepare, then how many slices of ginger and cloves of garlic. If the cook prefers extra potato, the remaining quantities can be adjusted once that choice is made.

Seasonings are measured when the cook is ready for them. Ingredients that go into the pan together can be mixed in one bowl. Those added at different stages are set aside separately. The cook places a bowl on their existing kitchen scale and presses tare. As they pour, the camera reads the display and the assistant tells them when to slow down and when to stop. It waits for the reading to settle before moving on. If a hand blocks the display, it asks the cook to pause. The cook can also speak the weight aloud.

### 3. Guide the cook at their own pace

Each prompt should answer two questions: “What do I do now?” and “How will I know when to move on?” For a recipe that calls for frying sliced ginger until fragrant, the assistant explains what change in colour or aroma to expect and which ingredient comes next. The cook can keep working without having to answer after every instruction.

Timing follows what is happening in the pan. For a stew timed from the boil, the timer starts when the cook confirms that the liquid has boiled and the heat is down. They can ask for a step again or ask how far to reduce a sauce. The first prototype uses spoken confirmation for key steps. Automatic recognition of ingredients entering the pan would need separate testing.

### 4. Use feedback the next time

After the meal, the assistant asks how it tasted and which step was hardest to judge. “The pork was a little too sour” should lead to a suggestion to use less vinegar next time the cook chooses that dish. “It tasted good, but I couldn't tell when the oil was ready” should keep the recipe and change the guidance: next time, explain the cue before the cook reaches that step. The cook can accept, change or dismiss a suggestion.

## Hardware and first demonstration

I plan to use my RDK X5, stereo camera, wired headset microphone, JBL speaker and ordinary digital kitchen scale. One practical constraint is already visible: my scale's display looks blue from directly above. My first test is to find an angle where the digits stay legible with a bowl on the scale and a hand pouring into it.

I have already run a live stereo camera preview and person detection on the X5. I plan to connect scale reading, recipe calculations and spoken guidance using ROS 2. I will test whether a vision model running on the X5's BPU can read the display continuously while the system listens for voice commands. Recipe quantities will come from a reference recipe and the measured ingredient weight. Scale reading, recipe dialogue and feedback handling are planned features.

The first demonstration will use Kung Pao chicken and yuxiang pork for dish-specific questions, then follow the sauce preparation for the pork. Several seasonings go into the same bowl, which makes the timing of each prompt easy to observe. The cook's actions should change what happens next: a hand over the display calls for a pause, a target weight calls for a stop, and feedback from the last meal can change the next recommendation.

## How I will test the prototype

These are proposed targets. I will record the results on the actual hardware.

| Test | Initial target |
|---|---|
| Dish-specific questions | For each of the two dishes, ask once for all ingredients and once for seasonings only. All four replies should address the dish and question asked. Preparation should wait for confirmation. |
| Reading the scale | Compare 20 stable camera readings with the actual display under fixed lighting. Aim for at least 18 exact matches. Cover the display separately and check that the assistant asks the cook to pause. |
| Timing the spoken prompt | Pour water towards a 20 g target in 10 trials. Record the settled weight after the cook hears the prompt and stops. Aim for 18–22 g in at least eight trials. |
| Applying feedback | Record “too sour” for the pork, then select it again at the same meat weight. The assistant should suggest less vinegar and explain why. The other dish should keep its usual quantities. |

I want someone who has never cooked Chinese food to feel they can pick a dish they want to eat, tie on an apron, and give it a try.
