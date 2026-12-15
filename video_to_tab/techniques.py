"""Check connections against the final flat note order before scoring or export."""

KINDS = ("hammer_on", "pull_off", "slide")


def valid_link(notes, link, previous):
    """Both endpoints must be consecutive attacks on one string."""
    source, target = link.get("source"), link.get("target")
    if (
        type(source) is not int
        or type(target) is not int
        or previous.get(target) != source
    ):
        return False
    a, b = notes[source], notes[target]
    if a["start"] >= b["start"]:
        return False
    x, y = a["fret"], b["fret"]
    return (
        (link["kind"] == "hammer_on" and x < y)
        or (link["kind"] == "pull_off" and x > y)
        or (link["kind"] == "slide" and x != y and min(x, y) > 0)
    )


def previous_notes(notes):
    last, previous = {}, {}
    for i in sorted(range(len(notes)), key=lambda j: notes[j]["start"]):
        string = notes[i]["string"]
        if string is None:
            continue
        if string in last:
            previous[i] = last[string]
        last[string] = i
    return previous


def annotations(events, techniques):
    """Map flat indices to event and string for both tablature renderers."""
    if not techniques:
        return {}, {}
    notes, positions = [], []
    for i, event in enumerate(events):
        for n in event["notes"]:
            notes.append(n)
            positions.append((i, n["string"]))
    previous = previous_notes(notes)
    links, strokes = {}, {}
    for mark in techniques:
        if mark["kind"] == "strum":
            members = mark["members"]
            if (
                mark["direction"] in ("up", "down", "unknown")
                and len(members) >= 2
                and all(type(j) is int and 0 <= j < len(notes) for j in members)
                and len({notes[j]["string"] for j in members}) == len(members)
            ):
                group = [positions[j] for j in members]
                strokes[min(i for i, _ in group)] = (mark["direction"], group)
        elif valid_link(notes, mark, previous):
            links[positions[mark["source"]]] = (mark["kind"], positions[mark["target"]])
    return links, strokes
