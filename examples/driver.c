/* Minimal C entry point for every example.
 *
 * xlc emits `xl_<name>` functions, never `main()`, so one C file supplies it.
 * Each example exports `fn run() -> void`; everything it prints comes from XL. */
void xl_run(void);

int main(void) {
    xl_run();
    return 0;
}
