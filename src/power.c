/* Package power sampling and energy integration from amdgpu hwmon. */
#define _XOPEN_SOURCE 700
#include "power.h"
#include <ctype.h>
#include <dirent.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

static double read_watts(const char *path) {
  char b[64]; const int fd = open(path, O_RDONLY);
  if (fd < 0) return -1;
  const ssize_t n = read(fd, b, sizeof b - 1); close(fd);
  if (n <= 0) return -1;
  b[n] = 0; return atof(b) * 1e-6;
}

int power_open_path(PowerMeter *m, const char *path) {
  memset(m, 0, sizeof *m);
  snprintf(m->path, sizeof m->path, "%s", path);
  return read_watts(m->path) < 0;
}

int power_open_pci(PowerMeter *m, const char *pci) {
  memset(m, 0, sizeof *m);
  char want[64]; size_t k = 0;
  for (; pci[k] && k + 1 < sizeof want; ++k) want[k] = (char)tolower((unsigned char)pci[k]);
  want[k] = 0;
  DIR *d = opendir("/sys/class/hwmon");
  if (!d) return 1;
  struct dirent *e; int found = 1;
  while (found && (e = readdir(d))) {
    if (e->d_name[0] == '.') continue;
    char p[512], name[64] = "", dev[512];
    snprintf(p, sizeof p, "/sys/class/hwmon/%s/name", e->d_name);
    FILE *f = fopen(p, "r");
    if (!f) continue;
    if (!fgets(name, sizeof name, f)) name[0] = 0;
    fclose(f);
    if (strncmp(name, "amdgpu", 6)) continue;
    snprintf(p, sizeof p, "/sys/class/hwmon/%s/device", e->d_name);
    if (!realpath(p, dev)) continue;
    const char *base = strrchr(dev, '/'); base = base ? base + 1 : dev;
    if (strcmp(base, want)) continue;
    snprintf(p, sizeof p, "/sys/class/hwmon/%s/power1_input", e->d_name);
    found = power_open_path(m, p);
  }
  closedir(d);
  return found;
}

static void *sampler(void *arg) {
  PowerMeter *m = (PowerMeter *)arg;
  const struct timespec dt = { 0, 20000000L };
  while (!m->stop) {
    nanosleep(&dt, NULL);
    const double w = read_watts(m->path), t = now();
    if (w < 0) continue;
    m->joules += 0.5 * (w + m->wlast) * (t - m->tlast);
    m->tlast = t; m->wlast = w; ++m->samples;
    if (w > m->wmax) m->wmax = w;
  }
  return NULL;
}

void power_start(PowerMeter *m) {
  m->joules = 0; m->samples = 0; m->wmax = 0; m->stop = 0;
  m->t0 = m->tlast = now(); m->wlast = read_watts(m->path);
  if (m->wlast < 0) m->wlast = 0;
  m->running = pthread_create(&m->th, NULL, sampler, m) == 0;
}

void power_stop(PowerMeter *m) {
  if (!m->running) return;
  m->stop = 1; pthread_join(m->th, NULL); m->running = 0;
  const double w = read_watts(m->path), t = now();
  if (w >= 0) { m->joules += 0.5 * (w + m->wlast) * (t - m->tlast); ++m->samples; }
  m->seconds = t - m->t0;
}
