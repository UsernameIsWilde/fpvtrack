"""
Track from video: builds the course a quad flew from its DVR alone, and follows other flights on it.

  build   one recording with a few laps  ->  the course seen from above (the camera's real path,
          worked out from the picture: structure from motion), and what each place of it looks like
  follow  another recording of the same course  ->  where on the course the quad is at every moment
          (by what the camera sees: place recognition), laps and lap times

Nothing here runs in real time; it is the reference the live version will be measured against.
"""
