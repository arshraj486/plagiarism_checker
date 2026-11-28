"""Generate 32 sample student submissions (5 topics x 5 original essays + 7 planted copies).

Run:  python tools/generate_sample_data.py
Ground truth of the planted cases is printed and written to sample_data/GROUND_TRUTH.md.
"""
import os
import re

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sample_data")

BANKS = {
"astronomy": """
Stars form when clouds of hydrogen gas collapse under their own gravity and begin fusing atoms at the core.
A light year measures the distance that light travels in one year, which is roughly nine trillion kilometres.
The Milky Way is a spiral galaxy that contains several hundred billion stars and a supermassive black hole at its centre.
Jupiter is the largest planet in the solar system and its great red spot is a storm older than modern telescopes.
Telescopes collect faint light from distant objects, and larger mirrors allow astronomers to see fainter and older galaxies.
A black hole has gravity so strong that nothing, not even light, can escape once it crosses the event horizon.
The moon orbits the earth every twenty seven days and its gravity pulls the oceans to create the tides.
Comets are icy bodies that develop glowing tails when they approach the sun and their frozen material evaporates.
Mars has a thin atmosphere and the largest volcano known in the solar system, called Olympus Mons.
Astronomers detect planets around other stars by measuring tiny dips in brightness as a planet crosses in front of its sun.
A supernova is the explosive death of a massive star, and it scatters heavy elements across the galaxy.
The expansion of the universe stretches light waves, which is why distant galaxies appear shifted toward red wavelengths.
Saturn is surrounded by rings made of ice and rock fragments that range in size from dust grains to boulders.
Solar eclipses happen when the moon passes between the sun and the earth and casts a shadow on the surface.
Neutron stars are the collapsed cores of giant stars and a teaspoon of their matter would weigh billions of tonnes.
Space probes such as Voyager have travelled beyond the planets and are now sending data from interstellar space.
The asteroid belt between Mars and Jupiter holds millions of rocky fragments left over from the formation of the planets.
Cosmic microwave radiation is the faint afterglow of the big bang and fills the entire sky in every direction.
Venus is hotter than Mercury because its thick clouds of carbon dioxide trap heat in a runaway greenhouse effect.
A galaxy cluster binds thousands of galaxies together, and most of its mass appears to be invisible dark matter.
Astronauts on the space station orbit the earth sixteen times a day and experience weightlessness during free fall.
The sun is a yellow dwarf star that has burned steadily for about four and a half billion years.
Nebulae are glowing clouds of gas and dust where new stars are born and old stars return their material.
Radio telescopes record emissions from pulsars and quasars that cannot be seen with ordinary optical instruments.
Meteor showers occur when the earth passes through trails of dust left behind by passing comets.
The Hubble telescope orbits above the atmosphere and has photographed galaxies more than thirteen billion light years away.
Gravity keeps planets in elliptical orbits around the sun, and Kepler described these paths with three simple laws.
Constellations are patterns of stars that ancient sailors used to navigate across the open ocean at night.
Rovers on Mars drill into rock to search for chemical signs that microbes once lived in ancient lakes.
A white dwarf is the slowly cooling remnant of a small star that has exhausted its nuclear fuel.
""",
"cooking": """
Sauté chopped onions in olive oil over medium heat until they turn soft and golden before adding garlic.
Fresh bread needs flour, water, salt and yeast, and the dough must rest so the gluten can develop elasticity.
A good risotto requires patient stirring while warm stock is added slowly so the rice releases its creamy starch.
Searing a steak in a very hot pan creates a brown crust that carries deep savoury flavour.
Fresh basil, ripe tomatoes and mozzarella make a simple salad that depends entirely on the quality of the ingredients.
Marinating chicken in yoghurt and spices for several hours keeps the meat tender and fragrant when it is grilled.
Whisk egg whites until stiff peaks form, then fold them gently into the batter to keep the soufflé light.
Slow cooked stews improve overnight because the flavours blend and the collagen in the meat turns into silky gelatin.
Sharp knives are safer than blunt ones because they cut cleanly and do not slip across the skin of vegetables.
Toast whole cumin and coriander seeds in a dry pan until fragrant, then grind them into a warm spice mix.
Pasta water should taste like the sea, and a ladle of the starchy liquid helps the sauce cling to the noodles.
Caramel forms when sugar melts and darkens, so watch the pan closely because it can burn within seconds.
Roasting vegetables at high temperature concentrates their natural sugars and gives the edges a sweet charred taste.
A vinaigrette combines three parts oil with one part vinegar, and mustard helps the two liquids emulsify.
Let cooked meat rest for ten minutes so the juices redistribute and do not run out when you slice it.
Pastry stays flaky when the butter is cold and the dough is handled quickly with cool fingertips.
Simmer dried lentils with bay leaves and carrots for twenty minutes to make a hearty and inexpensive soup.
Fermented foods such as kimchi and sauerkraut develop tangy flavour from bacteria that convert sugar into lactic acid.
Steam dumplings over boiling water until the wrappers turn translucent, then serve them with soy sauce and ginger.
Season food in layers throughout the cooking process rather than adding all the salt at the very end.
Fresh herbs such as parsley and chives should be added at the last moment to preserve their bright colour.
Curry pastes begin with fried aromatics, and coconut milk is added later to mellow the heat of the chillies.
A cast iron skillet holds heat evenly and becomes naturally non stick when it is seasoned with thin layers of oil.
Poach eggs in barely simmering water with a splash of vinegar so the whites set neatly around the yolk.
Baking powder produces bubbles when it meets moisture and heat, which makes cakes and pancakes rise.
Cooling cooked rice quickly and refrigerating it promptly prevents the growth of bacteria that cause food poisoning.
Dark chocolate should be melted gently over warm water because direct heat makes it seize into a grainy lump.
Stock made from roasted bones and vegetables simmered for hours becomes the foundation for sauces and soups.
Grilled fish is ready when the flesh turns opaque and flakes easily when pressed with a fork.
Zest from a lemon adds aromatic oils to desserts without the sharp acidity of the juice.
""",
"football": """
The striker controlled the long pass with one touch and fired a low shot into the corner of the net.
A compact defensive line pushes forward together to catch attackers in an offside position.
The goalkeeper dived to his left and tipped the penalty kick around the post to preserve the lead.
Midfielders link defence and attack by winning the ball, keeping possession and spreading passes to the wings.
The manager changed formation at half time and switched to three centre backs to protect a narrow advantage.
Fans filled the stadium with songs and flags as the home team walked out for the derby match.
A well worked corner kick began with a short pass and ended with a powerful header at the far post.
The referee consulted the video assistant before awarding a penalty for a clumsy tackle inside the box.
Young players in the academy train five days a week on passing drills, fitness and tactical awareness.
Pressing high up the pitch forces defenders into mistakes and wins the ball close to the opposition goal.
The league title was decided on the final weekend when the leaders won and their rivals dropped points.
Wingers sprint down the touchline and deliver crosses toward forwards waiting in the penalty area.
After a goalless first half the visitors scored twice in ten minutes and held on for a famous victory.
The transfer window saw the club sign a creative playmaker to replace the captain who retired.
Free kicks from outside the area reward players who can bend the ball over the wall and under the crossbar.
A yellow card warns a player for rough play, and a second booking means he must leave the pitch.
The women's team reached the cup final in front of a record crowd and lost narrowly on penalties.
Counter attacks succeed when the team wins possession deep and releases fast forwards into open space.
Injury time added five minutes, and the substitute scored a dramatic equaliser with the last kick of the game.
Captains lead by example, organise teammates on the pitch and speak with the referee about decisions.
The training ground focused on set pieces, with players practising throw ins, corners and defensive marking.
Statistics such as expected goals and pass completion help analysts judge how well a team really played.
A hat trick means one player has scored three goals in a single match.
The relegation battle tightened as three clubs near the bottom of the table all collected valuable points.
Goalkeepers must command their area, shout instructions to defenders and start attacks with accurate throws.
Supporters travelled across the country by coach and train to watch their side in the quarter final.
A cleverly timed through ball split the defence and left the forward alone against the keeper.
The pitch was heavy after hours of rain, which slowed the passing and favoured the more physical side.
Tournament football rewards teams that stay disciplined, defend together and take their few chances.
The coach praised the squad for its spirit after a gruelling away fixture in freezing weather.
""",
"climate": """
Burning coal, oil and gas releases carbon dioxide that traps heat in the atmosphere and warms the planet.
Glaciers and polar ice sheets are melting, and the meltwater is raising sea levels along every coastline.
Solar panels and wind turbines now generate electricity at a lower cost than many fossil fuel power stations.
Forests absorb carbon dioxide as they grow, so protecting them is one of the cheapest ways to limit warming.
Heatwaves, droughts and floods are becoming more frequent as global temperatures continue to climb.
Coral reefs bleach when oceans become too warm, and entire ecosystems of fish collapse with them.
Electric vehicles reduce emissions from transport, especially when the grid supplies power from renewable sources.
The Paris agreement commits nations to keep the rise in average temperature well below two degrees.
Methane from livestock and landfills is a potent greenhouse gas that warms the air faster than carbon dioxide.
Farmers adapt to changing rainfall by planting drought resistant crops and improving irrigation efficiency.
Cities can cut energy use by insulating buildings, expanding public transport and planting trees for shade.
Ocean acidification occurs when seawater absorbs carbon dioxide, which makes it harder for shellfish to build shells.
Recycling paper, metal and glass saves energy and reduces the waste that ends up in landfill sites.
Carbon taxes put a price on pollution and encourage companies to invest in cleaner technology.
Rising temperatures are shifting the habitats of birds and insects toward the poles and higher ground.
Scientists measure past climate by studying ice cores, tree rings and sediment layers from lake beds.
Hydrogen produced with renewable electricity could replace coal in steel making and heavy industry.
Wildfires burn larger areas each summer, releasing stored carbon and filling cities with unhealthy smoke.
Island nations face an existential threat because storm surges and rising seas contaminate fresh water supplies.
Energy storage in large batteries lets utilities save surplus solar power for use after sunset.
Wetlands and mangroves protect coastlines from storms while storing large amounts of carbon in their soil.
Young activists organised school strikes to demand faster government action on emissions.
Plant based diets lower the demand for farmland and cut the emissions linked to meat production.
Climate models simulate the atmosphere and oceans on supercomputers to forecast temperature and rainfall decades ahead.
Retrofitting old houses with heat pumps and better windows reduces heating bills and household emissions.
Permafrost thaws in the Arctic and releases methane that had been frozen in the ground for millennia.
International climate conferences bring negotiators together to set targets and share funding with poorer nations.
Hurricanes draw strength from warm seawater, and scientists expect the strongest storms to become more intense.
Carbon capture technology filters emissions from factories and stores the gas deep underground in rock formations.
Reducing food waste would cut emissions because rotting scraps in landfill produce methane.
""",
"computing": """
An algorithm is a finite sequence of instructions that transforms input data into the desired output.
A hash table stores key value pairs and finds a stored item in constant time on average.
Compilers translate source code written by programmers into machine instructions that a processor can execute.
Version control systems such as git record every change so that teams can merge work and undo mistakes.
A database index speeds up queries by letting the engine locate rows without scanning the whole table.
Recursion solves a problem by calling the same function on smaller inputs until a base case is reached.
Encryption scrambles data with a secret key so that only authorised readers can recover the message.
Operating systems schedule processes, manage memory and provide drivers that let software talk to hardware.
Binary search halves the range of a sorted array on every step, so it needs only logarithmic time.
Unit tests check small pieces of code automatically and catch bugs before the software reaches users.
The internet routes packets between networks using protocols such as TCP and IP.
Object oriented programming groups data and behaviour into classes that can inherit from one another.
A stack follows last in first out order, which makes it ideal for undoing actions and parsing expressions.
Machine learning models find patterns in large datasets and use them to predict outcomes for new examples.
Cloud computing lets companies rent servers by the hour instead of buying and maintaining their own hardware.
Debugging means reproducing a fault, inspecting variables and tracing the logic until the faulty line is found.
A queue releases items in the order they arrived, which suits print jobs and web server requests.
Cache memory keeps recently used data close to the processor to avoid slow trips to main memory.
Sorting algorithms such as merge sort divide the list, sort each half and combine the results efficiently.
Web browsers download HTML, style sheets and scripts and then render them as an interactive page.
Matrices store grids of numbers, and graphics programs multiply them to rotate and scale three dimensional models.
Relational databases organise information into tables linked by keys and are queried with SQL statements.
Passwords should be hashed with a salt so that a leaked database does not reveal the original secrets.
Garbage collection frees memory that a program no longer references so developers avoid manual cleanup.
A graph represents connections between nodes, and search algorithms explore it to find the shortest route.
Continuous integration builds and tests every commit to keep the main branch working at all times.
Interpreters run code line by line, which makes languages like Python quick to experiment with.
A heap keeps the smallest element at the top, so a priority queue can remove it in logarithmic time.
Open source projects let volunteers around the world read, improve and share the same codebase.
Application programming interfaces define how separate programs request data and respond to each other.
""",
}

SYNONYMS = {
    "league": "championship", "title": "crown", "decided": "settled", "final": "last", "weekend": "round",
    "leaders": "frontrunners", "won": "triumphed", "rivals": "challengers", "dropped": "lost",
    "wingers": "wide players", "sprint": "race", "touchline": "sideline", "deliver": "whip", "crosses": "centres",
    "toward": "to", "forwards": "attackers", "waiting": "lurking", "goalless": "scoreless", "visitors": "away side",
    "scored": "netted", "twice": "two times", "held": "clung", "famous": "celebrated", "victory": "win",
    "transfer": "recruitment", "window": "period", "sign": "buy", "creative": "inventive", "playmaker": "schemer",
    "replace": "succeed", "captain": "skipper", "retired": "quit", "reward": "favour", "bend": "curl",
    "wall": "barrier", "crossbar": "bar",
    "herbs": "leaves", "parsley": "coriander", "chives": "dill", "added": "stirred in", "moment": "minute",
    "preserve": "keep", "bright": "vivid", "colour": "hue", "begin": "start", "fried": "sizzled",
    "aromatics": "fragrant vegetables", "later": "afterwards", "mellow": "soften", "chillies": "peppers",
    "skillet": "pan", "holds": "retains", "evenly": "uniformly", "naturally": "over time", "seasoned": "oiled",
    "thin": "light", "layers": "coats", "poach": "gently cook", "barely": "hardly", "simmering": "bubbling",
    "splash": "dash", "whites": "egg whites", "neatly": "tidily", "produces": "creates", "bubbles": "gas",
    "moisture": "liquid", "rise": "puff up",
}


def sentences(topic):
    return [s.strip() for s in BANKS[topic].strip().splitlines() if s.strip()]


def paraphrase(sentence_list):
    def swap(match):
        w = match.group(0)
        rep = SYNONYMS.get(w.lower())
        if rep is None:
            return w
        return rep.capitalize() if w[0].isupper() else rep
    return [re.sub(r"[A-Za-z]+", swap, s) for s in sentence_list]


def write(name, sents):
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        f.write(" ".join(sents) + "\n")


def main():
    os.makedirs(OUT, exist_ok=True)
    for old in os.listdir(OUT):
        if old.endswith(".txt"):
            os.remove(os.path.join(OUT, old))

    essays = {}
    for topic in BANKS:
        bank = sentences(topic)
        for k in range(5):                       # five disjoint essays per topic
            essays[(topic, k + 1)] = bank[k * 5:(k + 1) * 5]
            write(f"{topic}_{k + 1:02d}.txt", essays[(topic, k + 1)])
    spare = {t: sentences(t)[25:] for t in BANKS}

    truth = []
    write("astronomy_06.txt", essays[("astronomy", 1)])
    truth.append("astronomy_06.txt  = exact copy of astronomy_01.txt")
    write("cooking_06.txt", essays[("cooking", 2)][:3] + spare["cooking"][:2])
    truth.append("cooking_06.txt    = 3 of 5 sentences copied from cooking_02.txt (60% overlap)")
    write("football_06.txt", paraphrase(essays[("football", 3)]))
    truth.append("football_06.txt   = synonym-swapped paraphrase of football_03.txt")
    write("climate_06.txt", list(reversed(essays[("climate", 2)])))
    truth.append("climate_06.txt    = sentences of climate_02.txt in reverse order")
    write("computing_06.txt", essays[("computing", 5)][:2] + spare["computing"][:3])
    truth.append("computing_06.txt  = 2 of 5 sentences copied from computing_05.txt (40% overlap)")
    write("mixed_01.txt", essays[("computing", 1)][:3] + essays[("climate", 4)][:3])
    truth.append("mixed_01.txt      = patchwork of computing_01.txt (3 sentences) + climate_04.txt (3 sentences)")
    write("cooking_07.txt", paraphrase(essays[("cooking", 5)]))
    truth.append("cooking_07.txt    = synonym-swapped paraphrase of cooking_05.txt")

    with open(os.path.join(OUT, "GROUND_TRUTH.md"), "w", encoding="utf-8") as f:
        f.write("Planted plagiarism cases in the sample set\n\n" + "\n".join(truth) + "\n")
    n = len([x for x in os.listdir(OUT) if x.endswith(".txt") and True])
    print(f"Wrote {n} documents to {os.path.abspath(OUT)}")
    print("\n".join(truth))


if __name__ == "__main__":
    main()
