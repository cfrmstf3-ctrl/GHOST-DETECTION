#ifndef GHOST_ALERT_SOUND_H
#define GHOST_ALERT_SOUND_H

#ifdef __cplusplus
extern "C" {
#endif

/* Plays an urgent multi-tone theft alarm asynchronously on a background thread. */
void ghost_play_alarm_async(void);

#ifdef __cplusplus
}
#endif

#endif /* GHOST_ALERT_SOUND_H */
