namespace paged_ep { const char* version(); }
int main() { return paged_ep::version() != nullptr ? 0 : 1; }