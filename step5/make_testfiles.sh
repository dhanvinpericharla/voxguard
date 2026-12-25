#!/bin/bash
# Test sounds for the website: one training recording in many file types, plus files that should be refused politely.
cd /voxguard/step5/testfiles; A=/voxguard/audio/clean; R=$A/R_L_1088-134315-0001.flac; F="ffmpeg -v error -y"
$F -i $R -ar 44100 -ac 2 good_44k_stereo.wav; $F -i $R -ar 8000 -c:a pcm_mulaw good_phone_mulaw.wav; $F -i $R -c:a pcm_s24le -ar 48000 good_48k_24bit.wav; $F -i $R -b:a 64k good.mp3; $F -i $R -c:a aac -b:a 64k good.m4a; $F -i $R -c:a libvorbis good.ogg; $F -i $R -c:a libopus -b:a 24k good.opus; $F -i $R -c:a libopus good.webm; cp $R good.flac
$F -f lavfi -i color=c=gray:s=160x120:r=5 -i $R -shortest -c:v libx264 -pix_fmt yuv420p -c:a aac good_video.mp4
$F -i $R -t 2 short_2s.wav; $F -i $R -t 4.6 short_4p6s.wav; $F -f lavfi -i anullsrc=r=16000:cl=mono -t 8 silence.wav; $F -f lavfi -i "anoisesrc=color=pink:r=16000:a=0.2" -t 10 noise.wav; $F -f lavfi -i "sine=f=262:d=12" -f lavfi -i "sine=f=330:d=12" -f lavfi -i "sine=f=392:d=12" -filter_complex "[0][1][2]amix=3,tremolo=f=2:d=0.6" tones.wav; $F -i $R -af "volume=0.0000005" -c:a pcm_f32le almost_silent.wav; $F -i $R -af "volume=60,alimiter=limit=1:level=false" loud_clipped.wav
: > empty.mp3; head -c 40000 /dev/urandom > broken.mp3; echo "this is not a sound" > text.wav; head -c 9000 good.mp3 > cut_off.mp3; head -c 60 good_44k_stereo.wav > header_only.wav
printf "file '%s'\n" $(for i in $(seq 1 48); do echo $R; done) > /tmp/l.txt; $F -f concat -safe 0 -i /tmp/l.txt -b:a 48k long_12min.mp3
$F -stream_loop 6 -i $R -ar 48000 -t 34 mic.wav; ls -la | awk '{print $5,$9}'
