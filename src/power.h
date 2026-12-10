#ifndef SIGR_POWER_H
#define SIGR_POWER_H
/* APU energy over a timed region: a thread samples the amdgpu hwmon package power every 20 ms
 * and integrates it with the trapezoid rule. */
#include <pthread.h>

typedef struct PowerMeter {
  char path[512];
  pthread_t th;
  int running;
  volatile int stop;
  double t0, tlast, wlast;   /* start time, time and watts of the last sample */
  double joules, seconds, wmax;
  long samples;
} PowerMeter;

int  power_open_path(PowerMeter *m, const char *path);   /* 0 if the file reads as a power */
int  power_open_pci(PowerMeter *m, const char *pci);     /* amdgpu hwmon of a PCI address, e.g. 0000:02:00.0 */
void power_start(PowerMeter *m);
void power_stop(PowerMeter *m);

#endif
