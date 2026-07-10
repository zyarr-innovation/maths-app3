import re
import json

INPUT_FILE = "maths_syllabus2.txt"
OUTPUT_FILE = "maths_syllabus2.json"

# Regex patterns
topic_pattern = re.compile(r'^Chapter \d+ — (.*)$')
subtopic_pattern = re.compile(r'^\d+\.\d+\s+—\s+(.*)$')

topics = []

current_topic = None
current_subtopic = None

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    lines = [line.strip() for line in f if line.strip()]

for line in lines:

    # Check for Topic
    topic_match = topic_pattern.match(line)
    if topic_match:

        # Save previous subtopic
        if current_subtopic is not None:
            current_topic["sub_topics"].append(current_subtopic)
            current_subtopic = None

        # Save previous topic
        if current_topic is not None:
            topics.append(current_topic)

        current_topic = {
            "topic": topic_match.group(1),
            "explanation": "",
            "sub_topics": []
        }

        continue

    # Check for Subtopic
    subtopic_match = subtopic_pattern.match(line)
    if subtopic_match:

        # Save previous subtopic
        if current_subtopic is not None:
            current_topic["sub_topics"].append(current_subtopic)

        current_subtopic = {
            "sub_topic": subtopic_match.group(1),
            "explanation": "",
            "examples": []
        }

        continue

    # Normal text belongs to explanation
    if current_subtopic is not None:
        if current_subtopic["explanation"]:
            current_subtopic["explanation"] += " "
        current_subtopic["explanation"] += line

    elif current_topic is not None:
        if current_topic["explanation"]:
            current_topic["explanation"] += " "
        current_topic["explanation"] += line


# Save final objects
if current_subtopic is not None:
    current_topic["sub_topics"].append(current_subtopic)

if current_topic is not None:
    topics.append(current_topic)

# Write JSON output
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(topics, f, indent=2, ensure_ascii=False)

print(f"JSON written to {OUTPUT_FILE}")