SMALL_SIDE = 440
LONG_ASPECT = 2.5
CAMERA_GROUPS = {"Camera", "Lens", "Exposure"}
THRESHOLD_KEYS = ("ai_at", "human_at", "max_spread", "calibrated")

NOT_GROUNDS = "An AI verdict is not grounds for an accusation on its own."

HEADLINES = {
    "likely_ai": "This image is likely AI-generated, but that is not grounds for an accusation on its own.",
    "likely_human": "This image is likely human-made.",
    "inconclusive": "The evidence does not support a clear answer either way.",
}
PROVENANCE_HEADLINE = "This file's signed credentials say it was created with AI."
CONFLICT_HEADLINE = (
    "The detector leans towards AI, but this file's signed credentials describe a camera capture."
)
CREDENTIAL_WARNINGS = {
    "untrusted": "The credentials come from an unrecognised signer",
    "invalid": "The credentials did not pass their checks",
    "unreadable": "The credentials could not be checked",
}
UNCHANGED = "This is shown as separate evidence and does not change the verdict."


def finding(kind, tone, title, detail):
    return {"kind": kind, "tone": tone, "title": title, "detail": detail}


def declares_ai(credentials):
    return credentials["status"] == "valid" and credentials["declares_ai"]


def declares_capture(credentials):
    return credentials["status"] == "valid" and credentials["declares_capture"]


def decide(detector, credentials):
    if declares_ai(credentials):
        return "likely_ai", "provenance"
    return detector["verdict"], "model"


def in_conflict(verdict, basis, credentials):
    return verdict == "likely_ai" and basis == "model" and declares_capture(credentials)


def headline(verdict, basis, credentials):
    if basis == "provenance":
        return PROVENANCE_HEADLINE
    if in_conflict(verdict, basis, credentials):
        return CONFLICT_HEADLINE
    return HEADLINES[verdict]


def band(score, thresholds):
    if score >= thresholds["ai_at"]:
        return "ai"
    if score <= thresholds["human_at"]:
        return "human"
    return "between"


def model_finding(detector):
    score, limits = detector["score"], detector["thresholds"]
    scale = (
        f"The detector's score is {score:.3f}, on a scale where 0 is closest to the human-made images "
        "it learned from and 1 is closest to the AI images."
    )
    if detector["verdict"] == "likely_ai":
        return finding(
            "model", "ai", "The detector found patterns common in AI images",
            f"{scale} Scores of {limits['ai_at']:.3f} or more are read as likely AI. {NOT_GROUNDS}",
        )
    if detector["verdict"] == "likely_human":
        return finding(
            "model", "human", "The detector found patterns common in human-made images",
            f"{scale} Scores of {limits['human_at']:.3f} or less are read as likely human-made.",
        )
    if detector["spread"] > limits["max_spread"]:
        reason = "The score changed too much between versions of the image to rely on it."
    else:
        reason = (
            f"Scores between {limits['human_at']:.3f} and {limits['ai_at']:.3f} "
            "are not clear enough to lean either way."
        )
    return finding("model", "neutral", "The detector could not reach a clear answer", f"{scale} {reason}")


def robustness_finding(detector):
    scores = [view["score"] for view in detector["views"]]
    limits = detector["thresholds"]
    spoken = (
        f"The image was checked in {len(scores)} versions, including cropped, recompressed and shrunk ones. "
        f"Scores ran from {min(scores):.3f} to {max(scores):.3f}."
    )
    if detector["spread"] > limits["max_spread"]:
        return finding(
            "robustness", "caution", "The versions disagreed",
            f"{spoken} A gap this wide means the result is not stable, so no lean is given.",
        )
    if len({band(score, limits) for score in scores}) > 1:
        return finding(
            "robustness", "caution", "Some versions gave a different reading",
            f"{spoken} They do not all fall on the same side of the detector's limits, so treat the result with extra care.",
        )
    return finding(
        "robustness", "neutral", "The versions agreed",
        f"{spoken} They all give the same reading.",
    )


def credentials_finding(credentials):
    status, detail = credentials["status"], credentials["detail"]
    signer = f" The signer is {credentials['issuer']}." if credentials["issuer"] else ""
    if declares_ai(credentials):
        return finding(
            "provenance", "ai", "Signed credentials say this image was created with AI",
            f"{detail}{signer} The verdict is based on that statement. {NOT_GROUNDS}",
        )
    if declares_capture(credentials):
        return finding(
            "provenance", "human", "Signed credentials describe a camera capture",
            f"{detail}{signer} {UNCHANGED}",
        )
    if status == "valid":
        return finding("provenance", "neutral", "Signed credentials are present", f"{detail}{signer} {UNCHANGED}")
    if status == "none":
        return finding(
            "provenance", "neutral", "No Content Credentials",
            "This file has no signed record of how it was made. Most images do not have one, so this says nothing either way.",
        )
    return finding("provenance", "caution", CREDENTIAL_WARNINGS[status], f"{detail} {UNCHANGED}")


def conflict_finding():
    return finding(
        "provenance", "caution", "The evidence points in different directions",
        "The detector leans towards AI, while signed credentials describe a camera capture. "
        "Look at both before drawing any conclusion.",
    )


def marker_finding(markers):
    tools = sorted({marker["tool"] for marker in markers if marker.get("tool")})
    named = f" It names {', '.join(tools)}." if tools else ""
    return finding(
        "metadata", "caution", "Unsigned text in the file mentions AI",
        f"The file contains text of the kind AI tools leave behind.{named} "
        "Anyone can add or edit this text, so it does not change the verdict.",
    )


def metadata_finding(metadata):
    if not metadata:
        return finding(
            "metadata", "neutral", "No descriptive metadata",
            "Many websites and apps remove metadata from images, so its absence is not a sign of AI.",
        )
    if CAMERA_GROUPS & {entry["group"] for entry in metadata}:
        return finding(
            "metadata", "neutral", "The file includes camera details",
            "Camera details can be useful context. They can also be edited or copied, so they do not change the verdict.",
        )
    return finding(
        "metadata", "neutral", "The file includes some metadata",
        "It can be useful context. It can also be edited or copied, so it does not change the verdict.",
    )


def quality_findings(width, height):
    short, long = sorted((width, height))
    found = []
    if short < SMALL_SIDE:
        found.append(finding(
            "quality", "caution", "This image is small",
            f"Its short side is {short} pixels. Below {SMALL_SIDE} pixels the detector has less detail to use, "
            "so the result is less reliable. Use a larger original if you have one.",
        ))
    if long > short * LONG_ASPECT:
        found.append(finding(
            "quality", "caution", "This image is very long or wide",
            "The verdict is based on its two ends and its centre, so some areas were not used for it.",
        ))
    return found


def build_findings(file, detector, provenance, verdict, basis):
    credentials = provenance["content_credentials"]
    found = [model_finding(detector), robustness_finding(detector), credentials_finding(credentials)]
    if in_conflict(verdict, basis, credentials):
        found.append(conflict_finding())
    if provenance["ai_markers"]:
        found.append(marker_finding(provenance["ai_markers"]))
    if provenance["metadata"] or not provenance["ai_markers"]:
        found.append(metadata_finding(provenance["metadata"]))
    return found + quality_findings(file["width"], file["height"])


def build_limitations(detector, verdict):
    notes = []
    if verdict == "likely_ai":
        notes.append(
            f"{NOT_GROUNDS} Ask the artist about their process, such as sketches, layers or "
            "work-in-progress files, before drawing conclusions."
        )
        notes.append("In testing, about 1 in 7 human-made digital artworks was wrongly called AI, far more than any other kind of image. Take extra care with digital art.")
    if verdict == "likely_human":
        notes.append(
            "AI images can be missed. In testing, about 1 in 17 AI images was called human-made, "
            "and Midjourney images were missed most."
        )
    notes += [
        "ArtReal can be wrong in both directions. Human-made art is sometimes read as AI, and AI images as human-made.",
        "The score is a raw detector output. It does not say how likely it is that the image was made with AI.",
        "Filters, retouching, upscaling, screenshots and heavy compression can change the result.",
        "An image can mix human and AI work. One verdict for the whole image cannot show how much of each there is.",
    ]
    if not detector["thresholds"]["calibrated"]:
        notes.append("The detector's limits are provisional and have not yet been calibrated on test images.")
    return notes


def build_report(file, detector, provenance):
    credentials = provenance["content_credentials"]
    verdict, basis = decide(detector, credentials)
    limits = {key: detector["thresholds"][key] for key in THRESHOLD_KEYS}
    return {
        "verdict": verdict,
        "basis": basis,
        "headline": headline(verdict, basis, credentials),
        "file": file,
        "detector": {**detector, "thresholds": limits},
        "provenance": provenance,
        "findings": build_findings(file, detector, provenance, verdict, basis),
        "limitations": build_limitations(detector, verdict),
    }
