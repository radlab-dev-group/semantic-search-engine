# Jak działa wyszukiwarka semantyczna za pośrednictwem MCP?

Wyszukiwarka udostępnia swoje funkcje agentom AI za pośrednictwem protokołu MCP (Model Context Protocol). Dzięki temu agent może samodzielnie korzystać z wyszukiwania dokumentów, pobierać ich treść i wykorzystywać odnalezione informacje do przygotowywania odpowiedzi na pytania użytkownika.

Cały proces przebiega następująco:

**1. Udostępnienie funkcji wyszukiwarki**

Po nawiązaniu połączenia agent AI otrzymuje listę dostępnych funkcji wyszukiwarki wraz z opisem ich działania i wymaganymi parametrami.

Dzięki temu wie, jakie operacje może wykonać, np.:
- sprawdzić dostępne zbiory dokumentów;
- wyszukać informacje w wybranym zbiorze;
- pobrać pełną treść dokumentu;
- wygenerować odpowiedź na podstawie wyników wyszukiwania;
- sprawdzić historię wcześniejszych zapytań.

**2. Pytanie użytkownika**

Użytkownik zadaje agentowi pytanie w naturalnym języku, np.:

„Co mówią regulaminy o retencji danych?”

Agent analizuje pytanie i decyduje, że do przygotowania odpowiedzi potrzebuje informacji z dokumentów. W związku z tym wybiera odpowiednie funkcje wyszukiwarki.

**3. Wybór zbioru dokumentów**

Agent może najpierw sprawdzić, jakie zbiory dokumentów są dostępne. Otrzymuje ich nazwy, opisy, liczbę dokumentów oraz domyślne ustawienia wyszukiwania.

Na tej podstawie wybiera odpowiedni zbiór, np. „regulaminy”.

**4. Uruchomienie wyszukiwania**

Agent przekazuje do wyszukiwarki pytanie oraz wybrany zbiór dokumentów.

Od tego momentu wyszukiwarka samodzielnie realizuje cały proces wyszukiwania:
- analizuje język i znaczenie zapytania;
- wyszukuje fragmenty dokumentów na podstawie podobieństwa znaczeniowego;
- dodatkowo sprawdza dopasowanie konkretnych słów i fraz;
- łączy wyniki z różnych metod wyszukiwania;
- ocenia ich trafność i porządkuje według dopasowania;
- uwzględnia ustawienia i filtry przypisane do danego zbioru.

**5. Przekazanie wyników agentowi**

Po zakończeniu wyszukiwania agent otrzymuje listę najlepiej dopasowanych fragmentów dokumentów.

Każdy wynik zawiera podstawowe informacje, takie jak nazwa dokumentu, numer strony, treść fragmentu oraz ocena jego dopasowania do zapytania.

Wyniki są przekazywane w zoptymalizowanej formie, tak aby agent otrzymał najważniejsze informacje bez konieczności przetwarzania dużych ilości zbędnych danych technicznych.

Każde wyszukiwanie otrzymuje również własny identyfikator, który pozwala później odwołać się do konkretnego zapytania i jego wyników.

**6. Pobranie pełnej treści dokumentu (opcjonalnie)**

Jeśli agent uzna, że odnalezione fragmenty nie dostarczają wystarczającego kontekstu, może skorzystać z kolejnej funkcji MCP i pobrać pełną treść wybranego dokumentu.

Dzięki temu może przeanalizować szerszy kontekst, a nie tylko pojedyncze