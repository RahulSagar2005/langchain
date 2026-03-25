from langchain.text_splitter import RecursiveCharacterTextSplitter 
text="""
Virat Kohli is one of the most celebrated cricketers of the modern era, known for his exceptional batting skills, consistency, and fierce competitive spirit. Born on November 5, 1988, in Delhi, he rose through the ranks of Indian cricket with remarkable determination and talent. Kohli first gained national attention after leading India to victory in the 2008 ICC Under-19 World Cup, which paved the way for his entry into the senior national team. Over the years, he has established himself as a prolific run-scorer across all formats of the game, admired for his technically sound batting and ability to perform under pressure.

Beyond his achievements with the bat, Virat Kohli has also been an influential leader and role model. As the former captain of the Indian cricket team, he emphasized fitness, aggression, and a winning mindset, transforming the team’s approach, especially in overseas conditions. His passion for the game, disciplined lifestyle, and commitment to excellence have inspired countless young cricketers in India and around the world. Off the field, Kohli is also known for his philanthropy and social initiatives, making him not just a sporting icon but a respected public figure as well.
"""
# initialize the splitter 
splitter=RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=0

)
chunks=splitter.split_text(text)
print(len(chunks))
print(chunks)