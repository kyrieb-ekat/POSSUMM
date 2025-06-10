# Notes for MEI neume extraction

This is a running section to keep track of small changes and alterations to the MEI bbox extraction procedure.
Small scale test with MS73 have proven to be pretty good, even though it did occur to me that these are
pre-Neon items, and so their bbox info is a little off.

I will, as a result of this, escalate to a low-mid size tests using corrected Einsie output files, which are

1. significantly more dense, notes-per-in^2
2. Neon-reviewed, and so have more correct bbox information
3. have a greater variety of neume labels, and will have correct(ed) neume labels from Gen in Neon

All of these will be, for now, tested in the small directories inside this repo: inside
neume-mapper-extractor/MEI/MEI_files/Einsie and MEI/MSS_Images/Einsie respectively. Eventually these paths will
point entirely to the external drive, which will have the several hundred images and MEI files from Einsie present.

Eventual full scale out of the gate will then be with Salzinnes, and using the corrected/final MS73 items to get a
good spread.

The updated MEi script has been altered to be much more robust for large scale testing and conduct. I have also added
a _lot_ of other tracking and print statements for tracking checks, issues, and other small tests.

Current input/run system should be as follows:

# First, analyze a few files to make sure everything looks right

## in lab( `./mei_neume_extractor.py --mei-dir /Users/kyriebouressa/Documents/neume-mapper-extractor/MEI/MEI_files/Einsie --output /Users/kyriebouressa/Documents/neume-mapper-extractor/MEI/extracted_neumes/Einsie --images /Users/kyriebouressa/Documents/neume-mapper-extractor/MEI/MSS_Images/Einsie --analyze-only`)

## at home/on the go

(./mei_neume_extractor.py --mei-dir /Users/ekaterina/Documents/POSSUMM/backend/dataset/local_dataset/MEI_files/Einsie --output /Users/ekaterina/Documents/neume-mapper-extractor/MEI/extracted_neumes/Einsie --images /Users/ekaterina/Documents/neume-mapper-extractor/MEI/MSS_Images/Einsie --analyze-only)

### from Expansion

`/volumes/Expansion/CH-E 611 Einsiedeln/Einsie_MEI`
(./mei_neume_extractor.py --mei-dir "/volumes/Expansion/CH-E 611 Einsiedeln/Einsie_MEI" --output /volumes/Expansion/extracted_neumes/Einsie_MEI_extractions/einsie_MEI_test --images /volumes/Expansion/CH-E 611 Einsiedeln/einsie_test --analyze-only)

./enhanced_mei_extractor.py \
 --mei-dir ~/external/test_mei_files \
--output ~/external/test_output \  
 --images ~/external/test_images \  
 --analyze-only

# Then run a small batch with verbose logging

(`./mei_neume_extractor.py --mei-dir /Users/kyriebouressa/Documents/neume-mapper-extractor/MEI/MEI_files/Einsie --output /Users/kyriebouressa/Documents/neume-mapper-extractor/MEI/extracted_neumes/Einsie --images /Users/kyriebouressa/Documents/neume-mapper-extractor/MEI/MSS_Images/Einsie --width-scale 2.5 --height-scale 2.7 --workers 2 --verbose`)

## from expanion/at home

python mei_neume_extractor.py --mei-dir "/volumes/Expansion/CH-E 611 Einsiedeln/Einsie_MEI" --output /volumes/Expansion/extracted_neumes/Einsie_MEI_extractions/einsie_MEI_test --images "/volumes/Expansion/CH-E 611 Einsiedeln/einsie_test" --width-scale 4.5 --height-scale 4.7 --workers 2 --verbose

./enhanced_mei_extractor.py \
 --mei-dir ~/external/test_mei_files \
 --output ~/external/extracted_neumes/MS73 \
 --images ~/external/test_images \
 --width-scale 2.5 \
 --height-scale 2.7 \
 --workers 4 \
 --verbose

# For production run on hundreds of files

./enhanced_mei_extractor.py \
 --mei-dir ~/external/all_mei_files \
 --output ~/external/extracted_neumes/MS73 \
 --images ~/external/all_images \
 --width-scale 2.5 \
 --height-scale 2.7 \
 --workers 8

```

# testing a singular file
# Test with a single file to see the difference
./mei_neume_extractor.py \
--mei-dir /path/to/single/mei/file \
--output /test/output \
--images /Users/kyriebouressa/Documents/neume-mapper-extractor/MEI/MSS_Images/Einsie \
--width-scale 3.0 --height-scale 3.5 --buffer 25 --min-width 60 --min-height 80
` ./mei_neume_extractor.py --mei-dir /Users/kyriebouressa/Documents/neume-mapper-extractor/MEI/MEI_files/Einsie/single_file --output /Users/kyriebouressa/Documents/neume-mapper-extractor/MEI/extracted_neumes/Einsie/buffer_test --images /Users/kyriebouressa/Documents/neume-mapper-extractor/MEI/MSS_Images/Einsie --width-scale 3.0 --height-scale 3.5 --buffer 25 --min-width 60 --min-height 80
```

# notes to self while testing

Einsie in both sets of MEI files—processed and reviewed once- do interesting things on 1r. Testing now with `reviewed once` on 1v.
Note: updated `def extract_image_filename` in `mei_neume_extractor.py` so that `lambda` is no longer hard-coding a hyphen into file names; default to underscores from now on.

## salzinnes

_to be done in 2 parts: matched_A and matched_B_ . Simply swap "A" with "B" for second run.
python mei_neume_extractor.py --mei-dir /volumes/Expansion/Salzinnes/salz_matched_mei_A --output /volumes/Expansion/extracted_neumes/Salzinnes_MEI_extractions --images /volumes/Expansion/Salzinnes/salz_matched_images_A --analyze-only
