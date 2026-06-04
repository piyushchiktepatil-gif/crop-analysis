"""
Label encoding / decoding utilities for the Crop Recommendation project.
"""


def decode_prediction(encoded_int, le):
    """Convert a single encoded integer back to the crop name."""
    return le.inverse_transform([encoded_int])[0]


def encode_label(crop_name, le):
    """Convert a single crop name to its encoded integer."""
    return int(le.transform([crop_name])[0])


def decode_batch(encoded_array, le):
    """Convert an array of encoded integers to a list of crop names."""
    return le.inverse_transform(encoded_array).tolist()
