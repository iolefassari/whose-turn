# Opens the clips of this folder one after the other in Praat's TextGrid editor and saves each TextGrid
# when you click. Run it from this folder: Praat > Open Praat script... > annotate.praat > Run.
form Annotate the pause clips
    natural First_clip 1
endform
list = Create Strings as file list: "clips", "clip*.TextGrid"
Sort
n = Get number of strings
i = first_clip
stop = 0
while i <= n and stop = 0
    selectObject: list
    file$ = Get string: i
    name$ = file$ - ".TextGrid"
    sound = Read from file: name$ + ".wav"
    grid = Read from file: name$ + ".TextGrid"
    selectObject: sound, grid
    View & Edit
    beginPause: "Clip " + string$ (i) + " of " + string$ (n) + ": " + name$
        comment: "Mark the pauses in the tier ""pause"" (p, b, o, x), then click below."
    clicked = endPause: "Save, next clip", "Save and stop", 1
    selectObject: grid
    Save as text file: name$ + ".TextGrid"
    removeObject: sound, grid
    if clicked = 2
        stop = 1
    endif
    i = i + 1
endwhile
removeObject: list
if stop = 1
    writeInfoLine: "Saved up to clip ", i - 1, ". Next time, start from clip ", i, "."
else
    writeInfoLine: "All ", n, " clips saved."
endif
