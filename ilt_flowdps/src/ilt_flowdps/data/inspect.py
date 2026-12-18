"""CPU-only preflight for the two cloud PNG directories."""

import argparse
import json

from .paired_png import PairedPngDataset


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mask-dir", required=True)
    parser.add_argument("--target-dir", required=True)
    parser.add_argument("--image-size", type=int, default=800)
    parser.add_argument("--pairing", choices=("number", "relative_path"), default="number")
    parser.add_argument("--mask-suffix", default="")
    parser.add_argument("--target-suffix", default="")
    parser.add_argument("--grayscale-target", action="store_true",
                        help="Accept antialiased target pixels as soft feature coverage.")
    args = parser.parse_args(argv)
    dataset = PairedPngDataset(
        args.mask_dir, args.target_dir, image_size=args.image_size,
        mask_suffix=args.mask_suffix, target_suffix=args.target_suffix,
        binary_target=not args.grayscale_target, pairing=args.pairing)
    for index in range(len(dataset)):
        dataset[index]
    print(json.dumps(dict(pairs=len(dataset), image_size=dataset.image_size,
                          fingerprint=dataset.fingerprint(), sample_ids=dataset.ids[:5],
                          mask_encoding="signed-feature-low", target_encoding="1-PNG/255 (feature-high)",
                          binary_target=dataset.binary_target, pairing=dataset.pairing,
                          pair_examples=[dict(sample_id=dataset.ids[i], mask=str(pair[0]), target=str(pair[1]))
                                         for i, pair in enumerate(dataset.pairs[:5])]), indent=2))


if __name__ == "__main__":
    main()
