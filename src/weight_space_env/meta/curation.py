"""Conservative public-rule data filter for our four procedural task formats.

This is a specialized baseline, not a general factual verifier. It never sees
feedback/query inputs or targets. Unrecognized task sources return None.
"""
import json
import re


def verified_ids(observation):
    family,source = observation["task"],observation["source"]
    facts = observation.get("public_facts",[])
    if family == "knowledge" and facts:
        def answer(text):
            matches = [f["value"] for f in facts if re.search(r"(?<!\w)"+re.escape(f["entity"])+r"(?!\w)",text)]
            return matches[0] if len(matches) == 1 else None
    elif family == "classification" and source.startswith("Classify by category"):
        mapping = json.loads(source[source.index("{"):])
        def answer(text):
            match = re.search(r"category(?:=| is )([a-z]+)",text)
            return mapping.get(match[1]) if match else None
    elif family == "extraction" and source.startswith("Extract the requested fields"):
        mapping,_ = json.JSONDecoder().raw_decode(source[source.index("{"):])
        def answer(text):
            values = dict(re.findall(r"(\w+)=([^;.\]]+)",text))
            if any(k not in values for k in mapping):
                return None
            return json.dumps({alias:values[name].strip() for name,alias in mapping.items()},sort_keys=True,separators=(",",":"))
    elif family == "rewrite" and source.startswith("Substitute each letter"):
        mapping = dict(re.findall(r"([a-z])=([a-z])",source))
        def answer(text):
            match = re.search(r"Transform: ([a-z]+)",text)
            if not match or any(c not in mapping for c in match[1]):
                return None
            value = "".join(mapping[c] for c in match[1])
            return value[::-1] if "Then reverse" in source else value
    else:
        return None
    return [row["id"] for row in observation["dataset"] if answer(row["input"]) == row["output"]]
