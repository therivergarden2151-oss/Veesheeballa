LLM for translating learned speech in canines.

Have you ever seen a talking Huskie on Youtube and wondered if that dog was really talking? Did it understand what it was saying? Could it answer direct questions? This project settles that debate with analytical proof.
Have you ever seen a talking Huskies on Youtube and wondered if that dog was really talking? Did it understand what it was saying? Could it answer direct questions? This project settles that debate with analytical proof.

This python based translation tool learns 7 specific words articulated by a dog.
This is only a 7-word model proof of concept, that can distinguish these 7 specific words, spoken by a dog, with up to 85% success rate.
This is only a 7-word model proof of concept, that can distinguish these 7 specific words, spoken by a dog, with up to 85% success rate using 21 testing samples.
Included are 3 working versions of python script to run,

Video walk-through on how to run program: https://www.youtube.com/watch?v=L75cblIQHoo
Example of how DataSet was collected: https://www.youtube.com/watch?v=Hpm3rrl_Dfs

Data-set was mostly created having the dog mimic, although sometimes prompted with a question, (ex. What is your name?.) In order to get the most reliable and predictable data-set, mimicry seems to work better than the latter. Dataset files are labeled according to the day they were created. For example: a file named otter_302 was the 3rd recording on the word "otter" on recording day 30. This allows an audit of the source files.

Here's a video example of how Data-Set was collected: https://www.youtube.com/watch?v=Hpm3rrl_Dfs

1.) Wav2Vec2 model -low accuracy (original design)
2.) Spectrogram Model- high accuracy
2.) Spectrogram Model (ResNet)- high accuracy
3.) Spectrogram Model 1.1 - added weights for adjustment and more detailed output

(Update 9/25/26) -I'm also working on a HuBERT model, which seems promising, but not ready for release yet.

Contents of the zip file:
1.) 30-50 audio samples of each of the 7 words, (spoken by a dog)
2.) python codes,
2.) Detailed notes about the words.
2.) Detailed notes about the words (example: words may be said by breaking a word into 2 parts, or as a whole. ("ground....hog" vs. groundhog)

This is the small version (under 25mb) The original file is 249mb, but this is all you need to run the test.

This is released for educational purposes; I retain all ownership of the dataset when it comes to commercial application.

This is released for educational purposes; I retain all ownership of the dataset when it comes to commercial application.

This data set is being released with the hopes someone will improve on the method. It also serves as the first overwhelming analytical proof that dogs can speak in learned language.
This data set is being released with the hopes someone will improve on the method. It also serves as the first overwhelming analytical proof that dogs can speak in learned language.

Keywords: vocal speech in dogs, LLM dog vocalizations, LLM decode animal communication, Veesheeballa Project
